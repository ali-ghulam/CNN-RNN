"""
Feature extraction methods for protein sequences, matching Figure 1:
AAC, DPC, PseAAC, DDE
"""
import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {a: i for i, a in enumerate(AA)}

# Standard codon-based expected dipeptide frequencies for DDE (from codon degeneracy)
CODON_COUNT = {
    'A': 4, 'R': 6, 'N': 2, 'D': 2, 'C': 2, 'Q': 2, 'E': 2, 'G': 4,
    'H': 2, 'I': 3, 'L': 6, 'K': 2, 'M': 1, 'F': 2, 'P': 4, 'S': 6,
    'T': 4, 'W': 1, 'Y': 2, 'V': 4
}
TOTAL_CODONS = 61  # sense codons


def clean_seq(seq):
    return ''.join(c for c in seq.upper() if c in AA)


def aac(seq):
    """Amino Acid Composition (20-dim)."""
    seq = clean_seq(seq)
    n = len(seq)
    vec = np.zeros(20)
    if n == 0:
        return vec
    for c in seq:
        vec[AA_INDEX[c]] += 1
    return vec / n


def dpc(seq):
    """Dipeptide Composition (400-dim)."""
    seq = clean_seq(seq)
    n = len(seq)
    vec = np.zeros(400)
    if n < 2:
        return vec
    for i in range(n - 1):
        a, b = seq[i], seq[i + 1]
        idx = AA_INDEX[a] * 20 + AA_INDEX[b]
        vec[idx] += 1
    return vec / (n - 1)


def dde(seq):
    """Dipeptide Deviation from Expected mean (400-dim)."""
    seq = clean_seq(seq)
    n = len(seq)
    vec = np.zeros(400)
    if n < 2:
        return vec
    # Dc: observed dipeptide composition (counts / (n-1))
    counts = np.zeros(400)
    for i in range(n - 1):
        a, b = seq[i], seq[i + 1]
        idx = AA_INDEX[a] * 20 + AA_INDEX[b]
        counts[idx] += 1
    dc = counts / (n - 1)

    # Tm: theoretical mean, Tv: theoretical variance
    tm = np.zeros(400)
    tv = np.zeros(400)
    for a in AA:
        for b in AA:
            idx = AA_INDEX[a] * 20 + AA_INDEX[b]
            cn_a = CODON_COUNT[a]
            cn_b = CODON_COUNT[b]
            tm_val = (cn_a / TOTAL_CODONS) * (cn_b / TOTAL_CODONS)
            tm[idx] = tm_val
            tv[idx] = tm_val * (1 - tm_val) / (n - 1)

    dde_vec = (dc - tm) / np.sqrt(tv + 1e-12)
    return dde_vec


# Chou's amphiphilic PseAAC physicochemical properties (normalized)
HYDROPHOBICITY = {
    'A': 0.62, 'R': -2.53, 'N': -0.78, 'D': -0.90, 'C': 0.29, 'Q': -0.85,
    'E': -0.74, 'G': 0.48, 'H': -0.40, 'I': 1.38, 'L': 1.06, 'K': -1.50,
    'M': 0.64, 'F': 1.19, 'P': 0.12, 'S': -0.18, 'T': -0.05, 'W': 0.81,
    'Y': 0.26, 'V': 1.08
}
HYDROPHILICITY = {
    'A': -0.5, 'R': 3.0, 'N': 0.2, 'D': 3.0, 'C': -1.0, 'Q': 0.2,
    'E': 3.0, 'G': 0.0, 'H': -0.5, 'I': -1.8, 'L': -1.8, 'K': 3.0,
    'M': -1.3, 'F': -2.5, 'P': 0.0, 'S': 0.3, 'T': -0.4, 'W': -3.4,
    'Y': -2.3, 'V': -1.5
}
SIDE_CHAIN_MASS = {
    'A': 15.0, 'R': 101.0, 'N': 58.0, 'D': 59.0, 'C': 47.0, 'Q': 72.0,
    'E': 73.0, 'G': 1.0, 'H': 82.0, 'I': 57.0, 'L': 57.0, 'K': 73.0,
    'M': 75.0, 'F': 91.0, 'P': 42.0, 'S': 31.0, 'T': 45.0, 'W': 130.0,
    'Y': 107.0, 'V': 43.0
}


def _normalize(d):
    vals = np.array(list(d.values()))
    mean = vals.mean()
    std = vals.std()
    return {k: (v - mean) / std for k, v in d.items()}


H1 = _normalize(HYDROPHOBICITY)
H2 = _normalize(HYDROPHILICITY)
M = _normalize(SIDE_CHAIN_MASS)


def pseaac(seq, lam=5, w=0.05):
    """
    Simplified (Type I) Pseudo Amino Acid Composition.
    Dimension = 20 + lam
    """
    seq = clean_seq(seq)
    n = len(seq)
    vec = np.zeros(20 + lam)
    if n <= lam:
        # fall back to plain AAC padded with zeros
        vec[:20] = aac(seq)
        return vec

    counts = np.zeros(20)
    for c in seq:
        counts[AA_INDEX[c]] += 1
    freq = counts / n

    def corr(ri, rj):
        return ((H1[ri] - H1[rj]) ** 2 + (H2[ri] - H2[rj]) ** 2 + (M[ri] - M[rj]) ** 2) / 3

    thetas = []
    for k in range(1, lam + 1):
        if n - k <= 0:
            thetas.append(0.0)
            continue
        s = sum(corr(seq[i], seq[i + k]) for i in range(n - k))
        thetas.append(s / (n - k))

    denom = 1 + w * sum(thetas)
    vec[:20] = freq / denom
    for i, th in enumerate(thetas):
        vec[20 + i] = (w * th) / denom
    return vec


def extract_all(seq, lam=5):
    """Return dict of all four feature vectors for a sequence."""
    return {
        'AAC': aac(seq),
        'DPC': dpc(seq),
        'DDE': dde(seq),
        'PseAAC': pseaac(seq, lam=lam),
    }
