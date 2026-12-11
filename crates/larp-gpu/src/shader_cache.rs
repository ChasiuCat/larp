//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content, by the translator
//! that translated it (the BLAKE3 of its sources and effective translation
//! settings, [`build`] / [`build_digest`]),
//! and by the rules by hash that apply to the container's program
//! (`larp_shader::emit::rules_for`), so a changed translator never serves
//! an old translation, one that did not change keeps its translations
//! through rebuilds and version-only releases, and a rule by hash edited,
//! added or removed translates again only the programs it applies to. Entries
//! go through `larp-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The build key excludes the crate version, canonicalizes translator
//! switches (`larp_shader::SWITCHES`) through [`collect_extra_switches`], and
//! omits off-by-default opt-in settings so cutting a patch release does not
//! invalidate cached translations and an unset or unread extra switch does not
//! perturb the settings digest.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use larp_pipeline::{Cache, Converter};
use larp_shader::emit::{HostShader, StaticSampler, UserData};
use larp_shader::resource::RootIndexedView;
use larp_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "shader cache: cannot be opened, every shader is translated afresh"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

const BUILD_KEY_DOMAIN: &[u8] = b"larp-shader-cache-build-v2";
const SETTINGS_KEY_DOMAIN: &[u8] = b"larp-shader-cache-settings-v1";

/// Canonical effective translation settings shared by [`build_digest`] and
/// [`settings_digest`]: every setting that changes emitted [`HostShader`]s,
/// independent of the translator sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SettingsKeyInputs<'a> {
    loop_limit: u32,
    view_heap_limit: u32,
    view_title_limit: u32,
    host_uses_wave32: bool,
    host_float_bits: u32,
    host_nvidia: bool,
    shader_opt: u32,
    loop_report: bool,
    mesh_edge_flags: bool,
    extra_switches: &'a BTreeMap<&'a str, Vec<u8>>,
}

/// Canonical inputs to [`build_digest`]: the translator's source digest and
/// the effective translation settings ([`SettingsKeyInputs`]) that change
/// emitted [`HostShader`]s.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BuildKeyInputs<'a> {
    sources_digest: [u8; 32],
    settings: SettingsKeyInputs<'a>,
}

fn hash_bytes(hash: &mut blake3::Hasher, bytes: &[u8]) {
    hash.update(&(bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

fn hash_tagged(hash: &mut blake3::Hasher, domain: &[u8], key: &[u8], value: &[u8]) {
    hash_bytes(hash, domain);
    hash_bytes(hash, key);
    hash_bytes(hash, value);
}

/// Length-prefixed BLAKE3 digest of `larp_shader::sources()` and this file
/// (the cache entry encoding).
fn sources_digest() -> [u8; 32] {
    sources_digest_from(larp_shader::sources().iter().copied())
}

fn sources_digest_from<'a>(sources: impl IntoIterator<Item = &'a str>) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    for source in sources.into_iter().chain([include_str!("shader_cache.rs")]) {
        hash_bytes(&mut hash, source.as_bytes());
    }
    *hash.finalize().as_bytes()
}

/// Canonicalizes `larp_shader::SWITCHES` from `lookup`:
/// - `LARP_SHADER_LOOP_LIMIT`, `LARP_SHADER_OPT`, `LARP_LOOP_REPORT` and
///   `LARP_MESH_EDGE_FLAGS` are represented by typed [`SettingsKeyInputs`]
///   fields rather than raw strings.
/// - Any other switch is omitted when unset (`None`), and otherwise included
///   by name and raw bytes (including present-empty `Some("")`, since `!= "0"`
///   switches treat an empty value as enabled).
fn collect_extra_switches<'a>(
    names: &[&'a str],
    mut lookup: impl FnMut(&str) -> Option<OsString>,
) -> BTreeMap<&'a str, Vec<u8>> {
    let mut extra = BTreeMap::<&'a str, Vec<u8>>::new();
    for &name in names {
        match name {
            "LARP_SHADER_LOOP_LIMIT"
            | "LARP_SHADER_OPT"
            | "LARP_LOOP_REPORT"
            | "LARP_MESH_EDGE_FLAGS" => {}
            _ => match lookup(name) {
                Some(value) => {
                    extra.insert(name, value.as_encoded_bytes().to_vec());
                }
                None => {
                    extra.remove(name);
                }
            },
        }
    }
    extra
}

fn hash_settings(hash: &mut blake3::Hasher, settings: &SettingsKeyInputs<'_>) {
    hash_bytes(hash, &settings.loop_limit.to_le_bytes());
    hash_bytes(hash, &settings.view_heap_limit.to_le_bytes());
    hash_bytes(hash, &settings.view_title_limit.to_le_bytes());
    hash_bytes(hash, &[u8::from(settings.host_uses_wave32)]);
    hash_bytes(hash, &settings.host_float_bits.to_le_bytes());
    hash_bytes(hash, &[u8::from(settings.host_nvidia)]);
    hash_bytes(hash, &settings.shader_opt.to_le_bytes());

    if settings.loop_report {
        hash_tagged(hash, b"opt", b"loop_report", &[1]);
    }
    if settings.mesh_edge_flags {
        hash_tagged(hash, b"opt", b"mesh_edge_flags", &[1]);
    }

    for (&name, value) in settings.extra_switches {
        hash_tagged(hash, b"switch", name.as_bytes(), value.as_slice());
    }
}

fn settings_digest_from(settings: &SettingsKeyInputs<'_>) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash_bytes(&mut hash, SETTINGS_KEY_DOMAIN);
    hash_settings(&mut hash, settings);
    *hash.finalize().as_bytes()
}

/// Deterministic build key for [`BuildKeyInputs`], independent of the crate
/// release version. Always-present settings use length-prefixed framing;
/// non-default optional settings and set extra switches follow as
/// length-prefixed `(domain, key, value)` records via [`hash_settings`].
fn build_digest(inputs: &BuildKeyInputs<'_>) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash_bytes(&mut hash, BUILD_KEY_DOMAIN);
    hash_bytes(&mut hash, &inputs.sources_digest);
    hash_settings(&mut hash, &inputs.settings);
    *hash.finalize().as_bytes()
}

fn with_current_settings<R>(f: impl FnOnce(&SettingsKeyInputs<'_>) -> R) -> R {
    let loop_limit = larp_shader::emit::loop_limit();
    // So are the view heap's null slot (it differs by host GPU) and the
    // null slot that ends the title's slots there (it follows from the
    // host's own regions, `descriptor/host.rs`): a translation cached
    // with another clamp must not be served.
    crate::descriptor::host::probe_view_limit();
    let extra_switches =
        collect_extra_switches(larp_shader::SWITCHES, |name| std::env::var_os(name));
    let settings = SettingsKeyInputs {
        loop_limit,
        view_heap_limit: larp_shader::emit::view_heap_limit(),
        view_title_limit: larp_shader::emit::view_title_limit(),
        host_uses_wave32: larp_shader::emit::host_uses_wave32(),
        host_float_bits: larp_shader::emit::host_float_bits(),
        // NVIDIA graphics stages read user data at rows the driver cannot know.
        host_nvidia: larp_shader::emit::host_nvidia(),
        shader_opt: larp_shader::emit::shader_opt(),
        loop_report: larp_shader::emit::loop_report(),
        mesh_edge_flags: larp_shader::emit::mesh_edge_flags(),
        extra_switches: &extra_switches,
    };
    f(&settings)
}

/// Canonical digest of the current effective translation settings (without
/// [`sources_digest`]), shared with [`crate::pipeline::manifest`].
pub(crate) fn settings_digest() -> [u8; 32] {
    with_current_settings(settings_digest_from)
}

/// What identifies this translator: [`build_digest`] over the core translator
/// sources ([`larp_shader::sources`]), this file's cache encoding, and the
/// effective translation settings. Scoped subsystem sources and rules by
/// hash remain part of the per-program key ([`cached`]).
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        with_current_settings(|settings| {
            let limit = settings.loop_limit;
            if limit != larp_shader::emit::DEFAULT_LOOP_LIMIT {
                tracing::info!(
                    limit,
                    "LARP_SHADER_LOOP_LIMIT: translated loops stop sooner"
                );
            }
            build_digest(&BuildKeyInputs {
                sources_digest: sources_digest(),
                settings: *settings,
            })
        })
    })
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| larp_shader::emit::translate(c).map_err(|e| e.to_string());
    translation(container, "shader.dxil", translate)
}

/// The quad mask variant of a pixel program's translation
/// (`larp_shader::emit::translate_quad_masked`), from the cache when there
/// is one: an entry of its own, beside the program's translation.
pub(crate) fn host_shader_quad_masked(container: &[u8]) -> Result<HostShader, String> {
    let translate = |c: &[u8]| larp_shader::emit::translate_quad_masked(c).map_err(|e| e.to_string());
    translation(container, "shader-quad-mask.dxil", translate)
}

fn translation(
    container: &[u8],
    id: &'static str,
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    match CACHE.get() {
        Some(cache) => cached(
            cache,
            id,
            build(),
            larp_shader::emit::host_uses_wave32(),
            larp_shader::emit::differs_by_diagnostics(container),
            &larp_shader::emit::rules_for(container),
            container,
            translate,
        ),
        None => translate(container),
    }
}

/// The cache entry's converter: the build, host wave mode, diagnostics mark,
/// rules and container in ([`KEYED`] bytes before the container), the encoded
/// translation out. `ran` tells a miss from a hit.
struct Translate<F> {
    /// The converter's name: the translation or its quad mask variant.
    id: &'static str,
    translate: F,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        self.id
    }
    fn version(&self) -> u32 {
        // Version 1 did not distinguish translations made for 32-lane hosts.
        2
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[KEYED..]).map_err(anyhow::Error::msg)?;
        let _zone = larp_tracy::zone!("shader cache: encode");
        Ok(encode(&shader))
    }
}

/// The key's bytes before the container: the build, the host wave mode, the
/// diagnostics mark and the rules.
const KEYED: usize = 32 + 1 + 1 + 32;

/// `diagnostics`: whether this build's translation of the container is one a
/// build without the diagnostics feature does not make
/// (`larp_shader::emit::differs_by_diagnostics`). Only those entries are
/// kept apart: every other translation is the same in both builds, which
/// share them. `rules`: the digest of the rules by hash that apply to the
/// container's program (`larp_shader::emit::rules_for`).
#[expect(clippy::too_many_arguments, reason = "Each per-entry cache key dimension is explicit.")]
fn cached(
    cache: &Cache,
    id: &'static str,
    build: &[u8; 32],
    wave32: bool,
    diagnostics: bool,
    rules: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let input = [&build[..], &[u8::from(wave32)], &[u8::from(diagnostics)], &rules[..], container].concat();
    debug_assert_eq!(input.len(), KEYED + container.len());
    let converter = Translate {
        id,
        translate,
        ran: AtomicBool::new(false),
    };
    for _ in 0..2 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        let read = {
            let _zone = larp_tracy::zone!("shader cache: read");
            std::fs::read(&path).ok().and_then(|b| decode(&b))
        };
        if let Some(shader) = read {
            let (counter, what) = if converter.ran.load(Ordering::Relaxed) {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::trace!(path = %path.display(), "shader cache: {what}");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "shader cache: entry unreadable, translated again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container)
}

const MAGIC: &[u8; 4] = b"VSH1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.half_views.len() as u32);
    for &(slot, dword) in &s.half_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    word(&mut out, s.half_accesses);
    for n in s.lds_meetings {
        word(&mut out, n);
    }
    word(&mut out, s.constant_reads.len() as u32);
    for &(slot, dword, end, computed) in &s.constant_reads {
        for value in [u32::from(slot), dword, end, computed] {
            word(&mut out, value);
        }
    }
    word(&mut out, s.slot_views.len() as u32);
    for &(slot, entry) in &s.slot_views {
        word(&mut out, u32::from(slot));
        word(&mut out, entry);
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let n = r.word()? as usize;
    let mut half_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let half_accesses = r.word()?;
    let lds_meetings = [r.word()?, r.word()?];
    let n = r.word()? as usize;
    let mut constant_reads = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        constant_reads.push((u8::try_from(r.word()?).ok()?, r.word()?, r.word()?, r.word()?));
    }
    let n = r.word()? as usize;
    let mut slot_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        slot_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
        half_views,
        half_accesses,
        lds_meetings,
        constant_reads,
        slot_views,
    })
}

#[cfg(test)]
pub(crate) mod tests;
