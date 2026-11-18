//! SHA-256 (FIPS 180-4), the one implementation of the workspace.
//!
//! Two callers need it. The cache (`crate::cache`) keys every file it
//! derives from a model by the hash of the published weight files, so every
//! load of a cached configuration hashes the source once, the 1.19 GB of
//! Qwen3-Embedding-0.6B and the 17 GB of the 9B's shards among them. The
//! `kernel-bench` tool names the files it read by the hash the harness
//! records (`shasum -a 256`).
//!
//! The compression function runs on the `ARMv8` SHA-2 instructions
//! (`SHA256H`, `SHA256H2`, `SHA256SU0`, `SHA256SU1`, the stable intrinsics of
//! `std::arch::aarch64`) where the CPU has them, which every Apple Silicon
//! chip does; the portable function of FIPS 180-4 is the fallback and the
//! oracle of the unit tests, which hold both to the same digests.
//!
//! [`Sha256`] hashes a stream: [`Sha256::update`] takes the bytes in pieces
//! of any length, [`Sha256::finish`] pads and returns the digest. [`hex`]
//! hashes one slice to 64 lowercase hex digits.

use std::fmt::Write as _;

/// The round constants of FIPS 180-4, section 4.2.2.
const K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

/// The initial hash value of FIPS 180-4, section 5.3.3.
const INITIAL: [u32; 8] =
    [0x6a09_e667, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a, 0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19];

/// The bytes of one message block.
const BLOCK: usize = 64;

/// A SHA-256 over a stream of bytes.
#[derive(Debug, Clone)]
pub struct Sha256 {
    state: [u32; 8],
    /// The bytes of an incomplete block, `pending_len` of them valid.
    pending: [u8; BLOCK],
    pending_len: usize,
    /// The message length in bytes so far.
    length: u64,
    /// Whether the compression runs on the `ARMv8` SHA-2 instructions.
    accelerated: bool,
}

impl Default for Sha256 {
    fn default() -> Self {
        Sha256::new()
    }
}

impl Sha256 {
    /// An empty hash, on the SHA-2 instructions where the CPU has them.
    #[must_use]
    pub fn new() -> Sha256 {
        Sha256::with_acceleration(accelerated())
    }

    /// An empty hash on the portable compression function, whatever the
    /// CPU: the oracle the tests hold the instructions to.
    #[must_use]
    pub fn portable() -> Sha256 {
        Sha256::with_acceleration(false)
    }

    fn with_acceleration(accelerated: bool) -> Sha256 {
        Sha256 { state: INITIAL, pending: [0; BLOCK], pending_len: 0, length: 0, accelerated }
    }

    /// Whether this hash compresses on the `ARMv8` SHA-2 instructions.
    #[must_use]
    pub fn is_accelerated(&self) -> bool {
        self.accelerated
    }

    /// Appends `data` to the message.
    pub fn update(&mut self, mut data: &[u8]) {
        self.length = self.length.wrapping_add(data.len() as u64);
        if self.pending_len > 0 {
            let take = (BLOCK - self.pending_len).min(data.len());
            self.pending[self.pending_len..self.pending_len + take].copy_from_slice(&data[..take]);
            self.pending_len += take;
            data = &data[take..];
            if self.pending_len < BLOCK {
                return;
            }
            let block = self.pending;
            self.compress(&block);
            self.pending_len = 0;
        }
        let whole = data.len() - data.len() % BLOCK;
        if whole > 0 {
            self.compress(&data[..whole]);
        }
        let rest = &data[whole..];
        self.pending[..rest.len()].copy_from_slice(rest);
        self.pending_len = rest.len();
    }

    /// Pads the message and returns its digest.
    #[must_use]
    pub fn finish(mut self) -> [u8; 32] {
        let bit_length = self.length.wrapping_mul(8);
        let mut tail = [0u8; 2 * BLOCK];
        tail[..self.pending_len].copy_from_slice(&self.pending[..self.pending_len]);
        tail[self.pending_len] = 0x80;
        let tail_len = if self.pending_len < BLOCK - 8 { BLOCK } else { 2 * BLOCK };
        tail[tail_len - 8..tail_len].copy_from_slice(&bit_length.to_be_bytes());
        self.compress(&tail[..tail_len]);
        let mut digest = [0u8; 32];
        for (chunk, word) in digest.chunks_exact_mut(4).zip(self.state) {
            chunk.copy_from_slice(&word.to_be_bytes());
        }
        digest
    }

    /// Pads the message and returns its digest as 64 lowercase hex digits.
    #[must_use]
    pub fn finish_hex(self) -> String {
        to_hex(&self.finish())
    }

    /// Compresses whole blocks into the state.
    fn compress(&mut self, blocks: &[u8]) {
        debug_assert_eq!(blocks.len() % BLOCK, 0);
        #[cfg(target_arch = "aarch64")]
        if self.accelerated {
            // SAFETY: `accelerated` is set only where the CPU reports the
            // `sha2` feature (`accelerated()`), which the function needs.
            unsafe { arm::compress(&mut self.state, blocks) };
            return;
        }
        for block in blocks.chunks_exact(BLOCK) {
            compress_portable(&mut self.state, block);
        }
    }
}

/// The SHA-256 of `data` as 64 lowercase hex digits.
#[must_use]
pub fn hex(data: &[u8]) -> String {
    let mut hash = Sha256::new();
    hash.update(data);
    hash.finish_hex()
}

/// Bytes as lowercase hex digits.
#[must_use]
pub fn to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(2 * bytes.len());
    for byte in bytes {
        write!(out, "{byte:02x}").expect("a string grows");
    }
    out
}

/// Whether the CPU has the `ARMv8` SHA-2 instructions.
fn accelerated() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("sha2")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

#[expect(clippy::many_single_char_names, reason = "the working variables carry the names of FIPS 180-4")]
fn compress_portable(state: &mut [u32; 8], block: &[u8]) {
    let mut w = [0u32; 64];
    for (i, chunk) in block.chunks_exact(4).enumerate() {
        w[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ (!e & g);
        let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    for (slot, value) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
        *slot = slot.wrapping_add(value);
    }
}

/// The compression function on the `ARMv8` SHA-2 instructions: the state as
/// the two vectors `ABCD` and `EFGH`, four rounds per `SHA256H`/`SHA256H2`
/// pair, the message schedule extended four words at a time by
/// `SHA256SU0`/`SHA256SU1`.
#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::{
        uint32x4_t, vaddq_u32, vld1q_u8, vld1q_u32, vreinterpretq_u32_u8, vrev32q_u8, vsha256h2q_u32, vsha256hq_u32,
        vsha256su0q_u32, vsha256su1q_u32, vst1q_u32,
    };

    use super::{BLOCK, K};

    /// Compresses the whole blocks of `blocks` into `state`.
    ///
    /// # Safety
    ///
    /// The CPU must have the `sha2` feature.
    #[target_feature(enable = "sha2")]
    pub(super) unsafe fn compress(state: &mut [u32; 8], blocks: &[u8]) {
        // SAFETY: every load and store below reads or writes 16 bytes inside
        // `state`, `K` or the current 64-byte block; the feature is the
        // caller's promise.
        unsafe {
            let mut abcd = vld1q_u32(state.as_ptr());
            let mut efgh = vld1q_u32(state.as_ptr().add(4));
            for block in blocks.chunks_exact(BLOCK) {
                let mut m = [
                    load_be(block.as_ptr()),
                    load_be(block.as_ptr().add(16)),
                    load_be(block.as_ptr().add(32)),
                    load_be(block.as_ptr().add(48)),
                ];
                let (abcd_in, efgh_in) = (abcd, efgh);
                for quad in 0..16 {
                    let words = m[quad % 4];
                    let with_k = vaddq_u32(words, vld1q_u32(K.as_ptr().add(4 * quad)));
                    let abcd_before = abcd;
                    abcd = vsha256hq_u32(abcd, efgh, with_k);
                    efgh = vsha256h2q_u32(efgh, abcd_before, with_k);
                    if quad < 12 {
                        // The four words of quad + 4 from those of quad to quad + 3.
                        let next = vsha256su0q_u32(m[quad % 4], m[(quad + 1) % 4]);
                        m[quad % 4] = vsha256su1q_u32(next, m[(quad + 2) % 4], m[(quad + 3) % 4]);
                    }
                }
                abcd = vaddq_u32(abcd, abcd_in);
                efgh = vaddq_u32(efgh, efgh_in);
            }
            vst1q_u32(state.as_mut_ptr(), abcd);
            vst1q_u32(state.as_mut_ptr().add(4), efgh);
        }
    }

    /// Four big-endian words from 16 bytes.
    #[target_feature(enable = "sha2")]
    unsafe fn load_be(at: *const u8) -> uint32x4_t {
        // SAFETY: the caller hands 16 readable bytes.
        unsafe { vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(at))) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The examples of FIPS 180-4's companion document (one block, two
    /// blocks) and the empty message, kept from the `kernel-bench` tool.
    #[test]
    fn the_known_answers_hold() {
        assert_eq!(hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        assert_eq!(hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(
            hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    /// The long examples of the NIST vectors: the 896-bit message and one
    /// million times `a`.
    #[test]
    fn the_long_known_answers_hold() {
        assert_eq!(
            hex(b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"),
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"
        );
        let mut hash = Sha256::new();
        for _ in 0..1000 {
            hash.update(&[b'a'; 1000]);
        }
        assert_eq!(hash.finish_hex(), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    }

    /// The instructions and the portable function agree on every length
    /// around the block and padding boundaries, fed in uneven pieces.
    #[test]
    fn the_instructions_agree_with_the_portable_function() {
        let data: Vec<u8> = (0..4099u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        for length in (0..200).chain([1023, 1024, 1025, 4099]) {
            let mut fast = Sha256::new();
            let mut slow = Sha256::portable();
            for piece in data[..length].chunks(37) {
                fast.update(piece);
                slow.update(piece);
            }
            assert_eq!(fast.finish(), slow.finish(), "length {length}");
        }
    }

    /// On Apple Silicon the instructions are there and used.
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    #[test]
    fn apple_silicon_hashes_on_the_instructions() {
        assert!(Sha256::new().is_accelerated());
    }
}
