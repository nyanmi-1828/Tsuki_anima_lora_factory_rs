//! Pure-Rust FP64 symmetric eigensolver, Cholesky solver, and Damped Spectral Orthogonalization.

/// Symmetrizes `a` (row-major `n x n`) and computes eigendecomposition via scale-invariant
/// Householder tridiagonalization + implicit QL (`O(n^3)` with cache-local row-major loops).
/// Returns `(eigenvalues_asc, eigenvectors)` where column `k` of `eigenvectors` (`n x n` row-major)
/// corresponds to `eigenvalues_asc[k]`.
pub fn sym_eigh_f64(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    if a.len() != n.saturating_mul(n) {
        return Err(format!("sym_eigh_f64: expected len {}, got {}", n * n, a.len()));
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err("sym_eigh_f64: input contains non-finite values".to_string());
    }
    if n == 1 {
        return Ok((vec![a[0]], vec![1.0]));
    }

    let mut z = vec![0.0f64; n * n];
    let mut max_abs = 0.0f64;
    for i in 0..n {
        let diag = a[i * n + i];
        z[i * n + i] = diag;
        max_abs = max_abs.max(diag.abs());
        for j in (i + 1)..n {
            let sym = 0.5 * (a[i * n + j] + a[j * n + i]);
            z[i * n + j] = sym;
            z[j * n + i] = sym;
            max_abs = max_abs.max(sym.abs());
        }
    }
    if max_abs == 0.0 {
        let mut eye = vec![0.0f64; n * n];
        for i in 0..n {
            eye[i * n + i] = 1.0;
        }
        return Ok((vec![0.0f64; n], eye));
    }

    let inv_norm = 1.0 / max_abs;
    for val in &mut z {
        *val *= inv_norm;
    }

    let mut d = vec![0.0f64; n];
    let mut e = vec![0.0f64; n];
    let mut u_buf = vec![0.0f64; n];
    let mut p_buf = vec![0.0f64; n];

    // 1. Householder tridiagonalization on lower triangle of `z`
    for i in (2..n).rev() {
        let l = i - 1;
        let row_i = &z[i * n..=i * n + l];
        let scale: f64 = row_i.iter().map(|v| v.abs()).sum();
        if scale == 0.0 {
            e[i] = row_i[l];
            d[i] = 0.0;
            continue;
        }
        let inv_s = 1.0 / scale;
        let mut h = 0.0f64;
        for k in 0..=l {
            let uk = row_i[k] * inv_s;
            u_buf[k] = uk;
            h += uk * uk;
        }
        let f = u_buf[l];
        let g = if f >= 0.0 { -h.sqrt() } else { h.sqrt() };
        e[i] = scale * g;
        h -= f * g;
        u_buf[l] = f - g;

        let row_i_mut = &mut z[i * n..=i * n + l];
        row_i_mut.copy_from_slice(&u_buf[..=l]);

        // p = (Z[0..=l, 0..=l] * u) / h using symmetric lower-triangular row access
        p_buf[..=l].fill(0.0);
        for j in 0..=l {
            let uj = u_buf[j];
            let z_row = &z[j * n..j * n + j];
            let mut acc = 0.0f64;
            for k in 0..j {
                let zjk = z_row[k];
                acc += zjk * u_buf[k];
                p_buf[k] += zjk * uj;
            }
            p_buf[j] += acc + z[j * n + j] * uj;
        }

        let inv_h = 1.0 / h;
        let mut f_dot = 0.0f64;
        for j in 0..=l {
            let pj = p_buf[j] * inv_h;
            p_buf[j] = pj;
            f_dot += pj * u_buf[j];
        }
        let hh = 0.5 * inv_h * f_dot;
        for j in 0..=l {
            p_buf[j] -= hh * u_buf[j];
        }

        for j in 0..=l {
            let uj = u_buf[j];
            let qj = p_buf[j];
            let z_row = &mut z[j * n..=j * n + j];
            for k in 0..=j {
                z_row[k] -= uj * p_buf[k] + qj * u_buf[k];
            }
        }
        d[i] = h;
    }
    e[1] = z[n];
    d[1] = 0.0;
    d[0] = 0.0;

    // 2. Accumulate orthogonal matrix `Q` in transposed layout `qt[col * n + row]`
    let mut qt = vec![0.0f64; n * n];
    for r in 0..n {
        qt[r * n + r] = 1.0;
    }
    for i in 2..n {
        let h = d[i];
        if h > 0.0 {
            let l = i - 1;
            let inv_h = 1.0 / h;
            let u_row = &z[i * n..=i * n + l];
            for col in 0..i {
                let q_col = &mut qt[col * n..=col * n + l];
                let mut dot = 0.0f64;
                for k in 0..=l {
                    dot += u_row[k] * q_col[k];
                }
                let s = dot * inv_h;
                for k in 0..=l {
                    q_col[k] -= s * u_row[k];
                }
            }
        }
    }
    for i in 0..n {
        d[i] = z[i * n + i];
    }
    for i in 0..(n - 1) {
        e[i] = e[i + 1];
    }
    e[n - 1] = 0.0;

    // 3. Implicit QL iterations on tridiagonal (d, e)
    for l in 0..n {
        let mut iter = 0usize;
        loop {
            let mut m = l;
            while m < n - 1 {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= 1e-15 * dd || dd + e[m].abs() == dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            if iter >= 60 {
                return Err(format!("sym_eigh_f64 QL did not converge on subdiagonal l={l}"));
            }
            iter += 1;

            let mut g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let mut r = g.hypot(1.0);
            g = d[m] - d[l] + e[l] / (g + if g >= 0.0 { r } else { -r });
            let mut s = 1.0f64;
            let mut c = 1.0f64;
            let mut p = 0.0f64;
            let mut broke_zero = false;

            for i in (l..m).rev() {
                let f = s * e[i];
                let b = c * e[i];
                r = f.hypot(g);
                e[i + 1] = r;
                if r == 0.0 {
                    d[i + 1] -= p;
                    e[m] = 0.0;
                    broke_zero = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;

                let (lo, hi) = qt.split_at_mut((i + 1) * n);
                let row_i = &mut lo[i * n..(i + 1) * n];
                let row_ip1 = &mut hi[0..n];
                for k in 0..n {
                    let fk = row_ip1[k];
                    let gk = row_i[k];
                    row_ip1[k] = s * gk + c * fk;
                    row_i[k] = c * gk - s * fk;
                }
            }
            if broke_zero {
                continue;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }

    let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (d[i] * max_abs, i)).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut evals = Vec::with_capacity(n);
    let mut evecs = vec![0.0f64; n * n];
    for (new_col, &(lam, old_col)) in pairs.iter().enumerate() {
        evals.push(lam);
        let src = &qt[old_col * n..(old_col + 1) * n];
        for r in 0..n {
            evecs[r * n + new_col] = src[r];
        }
    }
    Ok((evals, evecs))
}

/// Computes the lower-triangular Cholesky factor `L` (`n x n` row-major, `L L^T = A`)
/// of a symmetric positive definite matrix `A`.
pub fn cholesky_factor_f64(a: &[f64], n: usize) -> Result<Vec<f64>, String> {
    if a.len() != n.saturating_mul(n) {
        return Err(format!("cholesky_factor_f64: a len {} != {}", a.len(), n * n));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err("cholesky_factor_f64: non-finite input".to_string());
    }

    let max_diag = (0..n).map(|i| a[i * n + i].abs()).fold(0.0f64, f64::max);
    let min_pivot = (1e-15 * max_diag).max(1e-300);

    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.5 * (a[i * n + j] + a[j * n + i]);
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= min_pivot {
                    return Err(format!(
                        "cholesky_factor_f64: matrix not SPD at diag {i} (pivot={sum:.3e}, min={min_pivot:.3e})"
                    ));
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Solves `L X = B` (`transpose_l == false`) or `L^T X = B` (`transpose_l == true`)
/// where `L` is lower-triangular `n x n` row-major and `B` is `n x nrhs` row-major.
pub fn solve_lower_tri_f64(
    l: &[f64],
    b: &[f64],
    n: usize,
    nrhs: usize,
    transpose_l: bool,
) -> Result<Vec<f64>, String> {
    if l.len() != n.saturating_mul(n) {
        return Err(format!("solve_lower_tri_f64: l len {} != {}", l.len(), n * n));
    }
    if b.len() != n.saturating_mul(nrhs) {
        return Err(format!("solve_lower_tri_f64: b len {} != {}", b.len(), n * nrhs));
    }
    if n == 0 || nrhs == 0 {
        return Ok(vec![0.0; b.len()]);
    }
    if l.iter().any(|v| !v.is_finite()) || b.iter().any(|v| !v.is_finite()) {
        return Err("solve_lower_tri_f64: non-finite input".to_string());
    }
    for i in 0..n {
        let diag = l[i * n + i];
        if !diag.is_finite() || diag.abs() <= 1e-300 {
            return Err(format!("solve_lower_tri_f64: singular diagonal at {i} ({diag:.3e})"));
        }
    }

    let mut x = b.to_vec();
    if !transpose_l {
        for i in 0..n {
            let inv_diag = 1.0 / l[i * n + i];
            for col in 0..nrhs {
                let mut sum = x[i * nrhs + col];
                for k in 0..i {
                    sum -= l[i * n + k] * x[k * nrhs + col];
                }
                x[i * nrhs + col] = sum * inv_diag;
            }
        }
    } else {
        for i in (0..n).rev() {
            let inv_diag = 1.0 / l[i * n + i];
            for col in 0..nrhs {
                let mut sum = x[i * nrhs + col];
                for k in (i + 1)..n {
                    sum -= l[k * n + i] * x[k * nrhs + col];
                }
                x[i * nrhs + col] = sum * inv_diag;
            }
        }
    }
    Ok(x)
}

/// Solves `A * X = B` for SPD `A [n, n]` and `B [n, m]` (both row-major) using Cholesky.
pub fn cholesky_solve_spd_f64(
    a: &[f64],
    b: &[f64],
    n: usize,
    m: usize,
) -> Result<Vec<f64>, String> {
    if a.len() != n.saturating_mul(n) {
        return Err(format!("cholesky_solve_spd_f64: a len {} != {}", a.len(), n * n));
    }
    if b.len() != n.saturating_mul(m) {
        return Err(format!("cholesky_solve_spd_f64: b len {} != {}", b.len(), n * m));
    }
    if n == 0 || m == 0 {
        return Ok(vec![0.0; b.len()]);
    }
    let l = cholesky_factor_f64(a, n)?;
    let y = solve_lower_tri_f64(&l, b, n, m, false)?;
    solve_lower_tri_f64(&l, &y, n, m, true)
}

/// Computes the reduced Householder QR decomposition `A = Q R` for row-major `A [m, n]`.
/// Returns `(Q [m, k], R [k, n])` where `k = min(m, n)`, `Q^T Q = I_k`, and `R` is upper trapezoidal.
/// Preserves zero/tiny diagonal entries in `R` without failing so callers can inspect rank deficiency.
pub fn qr_reduced_f64(a: &[f64], m: usize, n: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    if a.len() != m.saturating_mul(n) {
        return Err(format!("qr_reduced_f64: a len {} != {}*{}", a.len(), m, n));
    }
    if m == 0 || n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err("qr_reduced_f64: non-finite input".to_string());
    }

    let k = m.min(n);
    let mut r_full = a.to_vec(); // [m, n]
    let mut reflectors: Vec<(Vec<f64>, f64)> = Vec::with_capacity(k);

    for col in 0..k {
        let len = m - col;
        let mut v = vec![0.0f64; len];
        let mut sq_sum = 0.0f64;
        for row in 0..len {
            let val = r_full[(col + row) * n + col];
            v[row] = val;
            sq_sum += val * val;
        }
        let norm_x = sq_sum.sqrt();
        if norm_x == 0.0 || len == 1 {
            // Identity reflector (leaves 1-element tail or exact zero column untouched)
            reflectors.push((Vec::new(), 0.0));
            continue;
        }
        let x0 = v[0];
        let alpha = if x0 >= 0.0 { -norm_x } else { norm_x };
        v[0] = x0 - alpha;
        let v_sq: f64 = v.iter().map(|z| z * z).sum();
        if v_sq <= 1e-300 {
            reflectors.push((Vec::new(), 0.0));
            continue;
        }
        let beta = 2.0 / v_sq;

        // Apply H = I - beta * v * v^T from the left to R[col..m, col..n] using row-major cache-local sweeps
        let width_r = n - col;
        let mut dots = vec![0.0f64; n];
        let d_r = &mut dots[..width_r];
        for row in 0..len {
            let vr = v[row];
            let r_row = &r_full[(col + row) * n + col..(col + row) * n + n];
            for j in 0..width_r {
                d_r[j] += vr * r_row[j];
            }
        }
        for d in d_r.iter_mut() {
            *d *= beta;
        }
        for row in 0..len {
            let vr = v[row];
            let r_row = &mut r_full[(col + row) * n + col..(col + row) * n + n];
            for j in 0..width_r {
                r_row[j] -= vr * d_r[j];
            }
        }
        // Zero strict subdiagonal noise explicitly
        r_full[col * n + col] = alpha;
        for row in 1..len {
            r_full[(col + row) * n + col] = 0.0;
        }
        reflectors.push((v, beta));
    }

    // Extract reduced R [k, n]
    let mut r_out = vec![0.0f64; k * n];
    for i in 0..k {
        r_out[i * n + i..i * n + n].copy_from_slice(&r_full[i * n + i..i * n + n]);
    }

    // Back-accumulate Q [m, k] = H_0 * ... * H_{k-1} * I_{m, k}
    let mut q_out = vec![0.0f64; m * k];
    for i in 0..k {
        q_out[i * k + i] = 1.0;
    }
    let mut q_dots = vec![0.0f64; k];
    for col in (0..k).rev() {
        let (ref v, beta) = reflectors[col];
        if beta == 0.0 {
            continue;
        }
        let len = m - col;
        let width_q = k - col;
        let d_q = &mut q_dots[..width_q];
        d_q.fill(0.0);
        for row in 0..len {
            let vr = v[row];
            let q_row = &q_out[(col + row) * k + col..(col + row) * k + k];
            for j in 0..width_q {
                d_q[j] += vr * q_row[j];
            }
        }
        for d in d_q.iter_mut() {
            *d *= beta;
        }
        for row in 0..len {
            let vr = v[row];
            let q_row = &mut q_out[(col + row) * k + col..(col + row) * k + k];
            for j in 0..width_q {
                q_row[j] -= vr * d_q[j];
            }
        }
    }

    Ok((q_out, r_out))
}

fn complete_orthonormal_columns(mat: &mut [f64], rows: usize, cols: usize, valid_cols: usize) {
    // Two-pass Modified Gram-Schmidt on existing valid_cols, then extend with unit vectors.
    for j in 0..cols {
        if j >= valid_cols {
            // Find standard basis direction with largest residual norm
            let mut best_norm_sq = -1.0f64;
            let mut best_vec = vec![0.0f64; rows];
            for e in 0..rows {
                let mut cand = vec![0.0f64; rows];
                cand[e] = 1.0;
                for _pass in 0..2 {
                    for prev in 0..j {
                        let dot: f64 = (0..rows).map(|r| cand[r] * mat[r * cols + prev]).sum();
                        for r in 0..rows {
                            cand[r] -= dot * mat[r * cols + prev];
                        }
                    }
                }
                let nsq: f64 = cand.iter().map(|v| v * v).sum();
                if nsq > best_norm_sq {
                    best_norm_sq = nsq;
                    best_vec = cand;
                    if nsq > 0.5 {
                        break;
                    }
                }
            }
            let norm = best_norm_sq.max(1e-300).sqrt();
            for r in 0..rows {
                mat[r * cols + j] = best_vec[r] / norm;
            }
            continue;
        }
        for _pass in 0..2 {
            for prev in 0..j {
                let dot: f64 = (0..rows)
                    .map(|r| mat[r * cols + j] * mat[r * cols + prev])
                    .sum();
                for r in 0..rows {
                    mat[r * cols + j] -= dot * mat[r * cols + prev];
                }
            }
        }
        let nsq: f64 = (0..rows).map(|r| mat[r * cols + j].powi(2)).sum();
        if nsq > 1e-24 {
            let inv = 1.0 / nsq.sqrt();
            for r in 0..rows {
                mat[r * cols + j] *= inv;
            }
        } else {
            // Degenerate column: treat as invalid and complete orthogonally
            complete_orthonormal_columns_single(mat, rows, cols, j);
        }
    }
}

fn complete_orthonormal_columns_single(mat: &mut [f64], rows: usize, cols: usize, col: usize) {
    let mut best_norm_sq = -1.0f64;
    let mut best_vec = vec![0.0f64; rows];
    for e in 0..rows {
        let mut cand = vec![0.0f64; rows];
        cand[e] = 1.0;
        for _pass in 0..2 {
            for prev in 0..col {
                let dot: f64 = (0..rows).map(|r| cand[r] * mat[r * cols + prev]).sum();
                for r in 0..rows {
                    cand[r] -= dot * mat[r * cols + prev];
                }
            }
        }
        let nsq: f64 = cand.iter().map(|v| v * v).sum();
        if nsq > best_norm_sq {
            best_norm_sq = nsq;
            best_vec = cand;
            if nsq > 0.5 {
                break;
            }
        }
    }
    let norm = best_norm_sq.max(1e-300).sqrt();
    for r in 0..rows {
        mat[r * cols + col] = best_vec[r] / norm;
    }
}

/// Computes the thin SVD `A = U diag(S) Vt` for row-major `A [m, n]` using scale-invariant
/// symmetric eigendecomposition on the smaller Gram matrix (`A^T A` or `A A^T`).
/// Returns `(U [m, k], S [k], Vt [k, n])` with `k = min(m, n)`, `S` descending, `U^T U = I_k`, `Vt Vt^T = I_k`.
/// Note: Forming the normal-equation Gram matrix squares the condition number, so singular values below
/// `~1e-8 * sigma_max` have limited relative accuracy (intended for top-rank subspace/LoRA truncation, not tiny singular values).
pub fn thin_svd_f64(
    a: &[f64],
    m: usize,
    n: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    if a.len() != m.saturating_mul(n) {
        return Err(format!("thin_svd_f64: a len {} != {}*{}", a.len(), m, n));
    }
    if m == 0 || n == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err("thin_svd_f64: non-finite input".to_string());
    }

    let k = m.min(n);
    let max_abs = a.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    if max_abs == 0.0 {
        let mut u = vec![0.0f64; m * k];
        let s = vec![0.0f64; k];
        let mut vt = vec![0.0f64; k * n];
        for i in 0..k {
            u[i * k + i] = 1.0;
            vt[i * n + i] = 1.0;
        }
        return Ok((u, s, vt));
    }

    let inv_scale = 1.0 / max_abs;
    if m >= n {
        // Gram = A_s^T @ A_s  [n, n]
        let mut gram = vec![0.0f64; n * n];
        for r in 0..m {
            let row = &a[r * n..(r + 1) * n];
            for i in 0..n {
                let ai = row[i] * inv_scale;
                if ai == 0.0 {
                    continue;
                }
                for j in i..n {
                    gram[i * n + j] += ai * (row[j] * inv_scale);
                }
            }
        }
        for i in 0..n {
            for j in (i + 1)..n {
                gram[j * n + i] = gram[i * n + j];
            }
        }
        let (evals_asc, evecs_asc) = sym_eigh_f64(&gram, n)?;
        let lam_max = evals_asc.last().copied().unwrap_or(0.0).max(0.0);
        let tol_ev = 1e-22 * lam_max;

        let mut s = vec![0.0f64; n];
        let mut vt = vec![0.0f64; n * n];
        let mut u = vec![0.0f64; m * n];
        let mut valid_cols = 0usize;

        for j in 0..n {
            let src_col = n - 1 - j;
            let ev = evals_asc[src_col].max(0.0);
            s[j] = ev.sqrt() * max_abs;
            for c in 0..n {
                vt[j * n + c] = evecs_asc[c * n + src_col];
            }
            if ev > tol_ev && lam_max > 0.0 {
                let inv_sig = 1.0 / ev.sqrt();
                for r in 0..m {
                    let row = &a[r * n..(r + 1) * n];
                    let mut acc = 0.0f64;
                    for c in 0..n {
                        acc += (row[c] * inv_scale) * vt[j * n + c];
                    }
                    u[r * n + j] = acc * inv_sig;
                }
                valid_cols += 1;
            }
        }
        complete_orthonormal_columns(&mut u, m, n, valid_cols);
        Ok((u, s, vt))
    } else {
        // m < n: Gram = A_s @ A_s^T  [m, m]
        let mut gram = vec![0.0f64; m * m];
        for i in 0..m {
            let ri = &a[i * n..(i + 1) * n];
            for j in i..m {
                let rj = &a[j * n..(j + 1) * n];
                let mut acc = 0.0f64;
                for c in 0..n {
                    acc += (ri[c] * inv_scale) * (rj[c] * inv_scale);
                }
                gram[i * m + j] = acc;
                gram[j * m + i] = acc;
            }
        }
        let (evals_asc, evecs_asc) = sym_eigh_f64(&gram, m)?;
        let lam_max = evals_asc.last().copied().unwrap_or(0.0).max(0.0);
        let tol_ev = 1e-22 * lam_max;

        let mut u = vec![0.0f64; m * m];
        let mut s = vec![0.0f64; m];
        // Build V [n, m] first so columns can use complete_orthonormal_columns, then transpose to Vt [m, n]
        let mut v_mat = vec![0.0f64; n * m];
        let mut valid_cols = 0usize;

        for j in 0..m {
            let src_col = m - 1 - j;
            let ev = evals_asc[src_col].max(0.0);
            s[j] = ev.sqrt() * max_abs;
            for r in 0..m {
                u[r * m + j] = evecs_asc[r * m + src_col];
            }
            if ev > tol_ev && lam_max > 0.0 {
                let inv_sig = 1.0 / ev.sqrt();
                for c in 0..n {
                    let mut acc = 0.0f64;
                    for r in 0..m {
                        acc += (a[r * n + c] * inv_scale) * u[r * m + j];
                    }
                    v_mat[c * m + j] = acc * inv_sig;
                }
                valid_cols += 1;
            }
        }
        complete_orthonormal_columns(&mut v_mat, n, m, valid_cols);
        let mut vt = vec![0.0f64; m * n];
        for c in 0..n {
            for j in 0..m {
                vt[j * n + c] = v_mat[c * m + j];
            }
        }
        Ok((u, s, vt))
    }
}

/// Damped Spectral Orthogonalization matching `tsuki_anima/yunagi_muon.py::damped_spectral_orthogonalize`.
pub fn damped_spectral_orthogonalize_f32(
    x: &[f32],
    rows: usize,
    cols: usize,
    tau: f64,
    frob_snap: bool,
) -> Result<Vec<f32>, String> {
    if x.len() != rows.saturating_mul(cols) {
        return Err(format!(
            "damped_spectral_orthogonalize_f32: len {} != {}*{}",
            x.len(),
            rows,
            cols
        ));
    }
    if rows == 0 || cols == 0 {
        return Err("damped_spectral_orthogonalize_f32: empty matrix".to_string());
    }
    if !tau.is_finite() || tau < 0.0 {
        return Err(format!("damped_spectral_orthogonalize_f32: tau must be >= 0.0 and finite, got {tau}"));
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err("damped_spectral_orthogonalize_f32: input contains non-finite values".to_string());
    }

    let mut max_abs = 0.0f64;
    let mut frob_sq = 0.0f64;
    for &v in x {
        let fv = v as f64;
        max_abs = max_abs.max(fv.abs());
        frob_sq += fv * fv;
    }
    if max_abs == 0.0 || frob_sq.sqrt() <= 1e-30 {
        return Ok(vec![0.0f32; rows * cols]);
    }
    let inv_scale = 1.0 / max_abs;

    let transposed = rows > cols;
    let (r_s, c_s) = if transposed { (cols, rows) } else { (rows, cols) };

    let mut cur64 = vec![0.0f64; r_s * c_s];
    if transposed {
        for r in 0..rows {
            for c in 0..cols {
                cur64[c * rows + r] = (x[r * cols + c] as f64) * inv_scale;
            }
        }
    } else {
        for i in 0..x.len() {
            cur64[i] = (x[i] as f64) * inv_scale;
        }
    }

    // gram = cur64 @ cur64^T  [r_s, r_s]
    let mut gram = vec![0.0f64; r_s * r_s];
    for i in 0..r_s {
        for j in i..r_s {
            let mut acc = 0.0f64;
            let row_i = &cur64[i * c_s..(i + 1) * c_s];
            let row_j = &cur64[j * c_s..(j + 1) * c_s];
            for k in 0..c_s {
                acc += row_i[k] * row_j[k];
            }
            gram[i * r_s + j] = acc;
            gram[j * r_s + i] = acc;
        }
    }

    let (lam, evecs) = sym_eigh_f64(&gram, r_s)?;
    let lam_max = lam.iter().copied().fold(0.0f64, f64::max);
    if lam_max <= 1e-24 {
        return Ok(vec![0.0f32; rows * cols]);
    }

    let mut inv_sqrt = vec![0.0f64; r_s];
    if tau > 0.0 {
        let damping = (tau * tau) * lam_max;
        for (k, &lk) in lam.iter().enumerate() {
            let denom = (lk + damping).max(1e-24);
            inv_sqrt[k] = 1.0 / denom.sqrt();
        }
    } else {
        let thresh = (1e-12 * lam_max).max(1e-24);
        for (k, &lk) in lam.iter().enumerate() {
            inv_sqrt[k] = if lk > thresh { 1.0 / lk.sqrt() } else { 0.0 };
        }
    }

    // orth_left = V @ diag(inv_sqrt) @ V^T  [r_s, r_s]
    let mut orth_left = vec![0.0f64; r_s * r_s];
    for i in 0..r_s {
        for j in i..r_s {
            let mut acc = 0.0f64;
            for k in 0..r_s {
                acc += evecs[i * r_s + k] * inv_sqrt[k] * evecs[j * r_s + k];
            }
            orth_left[i * r_s + j] = acc;
            orth_left[j * r_s + i] = acc;
        }
    }

    // out64 = orth_left @ cur64  [r_s, c_s]
    let mut out64 = vec![0.0f64; r_s * c_s];
    for i in 0..r_s {
        let o_row = &mut out64[i * c_s..(i + 1) * c_s];
        for k in 0..r_s {
            let w = orth_left[i * r_s + k];
            let c_row = &cur64[k * c_s..(k + 1) * c_s];
            for j in 0..c_s {
                o_row[j] += w * c_row[j];
            }
        }
    }

    if frob_snap {
        let norm = out64.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm > 1e-12 {
            let target_norm = (rows.min(cols) as f64).sqrt();
            let scale = target_norm / norm;
            for v in &mut out64 {
                *v *= scale;
            }
        }
    }

    let mut out = vec![0.0f32; rows * cols];
    if transposed {
        for c in 0..cols {
            for r in 0..rows {
                out[r * cols + c] = out64[c * rows + r] as f32;
            }
        }
    } else {
        for i in 0..out64.len() {
            out[i] = out64[i] as f32;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sym_eigh_reconstruction_and_orthogonality() {
        let a = vec![
            4.0, 1.0, -2.0, 0.5,
            1.0, 3.0, 0.5, -1.0,
            -2.0, 0.5, 5.0, 1.5,
            0.5, -1.0, 1.5, 2.0,
        ];
        let n = 4;
        let (evals, evecs) = sym_eigh_f64(&a, n).unwrap();
        for w in evals.windows(2) {
            assert!(w[0] <= w[1]);
        }
        // V^T V == I and V diag(evals) V^T == A
        for i in 0..n {
            for j in 0..n {
                let mut dot = 0.0;
                let mut rec = 0.0;
                for k in 0..n {
                    dot += evecs[k * n + i] * evecs[k * n + j];
                    rec += evecs[i * n + k] * evals[k] * evecs[j * n + k];
                }
                let expected_id = if i == j { 1.0 } else { 0.0 };
                assert!((dot - expected_id).abs() < 1e-12, "V^T V[{i},{j}]={dot}");
                assert!((rec - a[i * n + j]).abs() < 1e-11, "rec[{i},{j}]={rec} vs {}", a[i * n + j]);
            }
        }
    }

    #[test]
    fn test_cholesky_solve_spd() {
        let a = vec![6.0, 2.0, 1.0, 2.0, 5.0, 2.0, 1.0, 2.0, 4.0];
        let x_true = vec![1.0, -2.0, 3.0, 0.5, 1.5, -0.5]; // 3x2
        let mut b = vec![0.0; 6];
        for i in 0..3 {
            for col in 0..2 {
                for k in 0..3 {
                    b[i * 2 + col] += a[i * 3 + k] * x_true[k * 2 + col];
                }
            }
        }
        let x_sol = cholesky_solve_spd_f64(&a, &b, 3, 2).unwrap();
        for (s, t) in x_sol.iter().zip(x_true.iter()) {
            assert!((s - t).abs() < 1e-12, "{s} vs {t}");
        }
    }

    #[test]
    fn test_dso_tau0_is_exact_polar_factor() {
        // Full-rank 4x8 and tall 8x4 matrices (using i^2 + cos to avoid trig rank deficiency)
        let mat: Vec<f32> = (0..32)
            .map(|i| ((i as f32 * 0.37).sin()) * 2.0 + (((i * i + 3) as f32) * 0.19).cos())
            .collect();
        let u = damped_spectral_orthogonalize_f32(&mat, 4, 8, 0.0, false).unwrap();
        // U U^T == I_4
        for i in 0..4 {
            for j in 0..4 {
                let dot: f64 = (0..8).map(|k| (u[i * 8 + k] as f64) * (u[j * 8 + k] as f64)).sum();
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((dot - target).abs() < 1e-5, "U U^T[{i},{j}]={dot}");
            }
        }
        // Tall 8x4: U^T U == I_4 and frob_snap gives sqrt(4) == 2
        let u_tall = damped_spectral_orthogonalize_f32(&mat, 8, 4, 0.05, true).unwrap();
        let fnorm: f64 = u_tall.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
        assert!((fnorm - 2.0).abs() < 1e-5, "frob_snap norm={fnorm}");
    }

    #[test]
    fn test_dso_scale_invariance_tiny_1e_9() {
        let mat: Vec<f32> = (0..32)
            .map(|i| (((i as f32 * 0.37).sin()) * 2.0 + (((i * i + 3) as f32) * 0.19).cos()) * 1e-9)
            .collect();
        let u = damped_spectral_orthogonalize_f32(&mat, 4, 8, 0.0, true).unwrap();
        for i in 0..4 {
            for j in 0..4 {
                let dot: f64 = (0..8).map(|k| (u[i * 8 + k] as f64) * (u[j * 8 + k] as f64)).sum();
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((dot - target).abs() < 1e-5, "1e-9 DSO U U^T[{i},{j}]={dot}");
            }
        }
        assert!(damped_spectral_orthogonalize_f32(&mat, 4, 8, -0.1, true).is_err());
    }

    #[test]
    fn test_sym_eigh_zero_diag_and_cholesky_tiny_scale() {
        let a = vec![0.0, 1.0, 1.0, 0.0];
        let (evals, _) = sym_eigh_f64(&a, 2).unwrap();
        assert!((evals[0] + 1.0).abs() < 1e-12 && (evals[1] - 1.0).abs() < 1e-12);

        let spd = vec![1e-22, 0.0, 0.0, 2e-22];
        let b = vec![3e-22, 6e-22];
        let x = cholesky_solve_spd_f64(&spd, &b, 2, 1).unwrap();
        assert!((x[0] - 3.0).abs() < 1e-12 && (x[1] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn test_cholesky_factor_and_tri_solves() {
        let a = vec![6.0, 2.0, 1.0, 2.0, 5.0, 2.0, 1.0, 2.0, 4.0];
        let n = 3;
        let l = cholesky_factor_f64(&a, n).unwrap();
        // Check L is strictly lower triangular and L L^T == A
        for i in 0..n {
            for j in 0..n {
                if j > i {
                    assert_eq!(l[i * n + j], 0.0);
                }
                let mut rec = 0.0;
                for k in 0..n {
                    rec += l[i * n + k] * l[j * n + k];
                }
                assert!((rec - a[i * n + j]).abs() < 1e-12);
            }
        }
        let b = vec![1.0, -2.0, 3.0, 0.5, 1.5, -0.5];
        let y = solve_lower_tri_f64(&l, &b, n, 2, false).unwrap();
        for i in 0..n {
            for col in 0..2 {
                let mut ly = 0.0;
                for k in 0..=i {
                    ly += l[i * n + k] * y[k * 2 + col];
                }
                assert!((ly - b[i * 2 + col]).abs() < 1e-12);
            }
        }
        let z = solve_lower_tri_f64(&l, &y, n, 2, true).unwrap();
        let x_direct = cholesky_solve_spd_f64(&a, &b, n, 2).unwrap();
        for (a_val, b_val) in z.iter().zip(x_direct.iter()) {
            assert!((a_val - b_val).abs() < 1e-12);
        }
    }

    #[test]
    fn test_qr_reduced_tall_wide_and_rank_deficient() {
        // Tall 6x4 with col 2 == 2*col 0 + col 1 (rank deficient at col 2)
        let m = 6;
        let n = 4;
        let mut a = vec![0.0f64; m * n];
        for r in 0..m {
            let c0 = (r as f64 * 0.7).sin() + 1.0;
            let c1 = (r as f64 * 0.4).cos() + 0.5;
            let c2 = 2.0 * c0 - c1; // linearly dependent!
            let c3 = ((r * r + 1) as f64 * 0.31).sin();
            a[r * n] = c0;
            a[r * n + 1] = c1;
            a[r * n + 2] = c2;
            a[r * n + 3] = c3;
        }
        let k = m.min(n);
        let (q, r_mat) = qr_reduced_f64(&a, m, n).unwrap();
        // Q^T Q == I_k
        for i in 0..k {
            for j in 0..k {
                let dot: f64 = (0..m).map(|row| q[row * k + i] * q[row * k + j]).sum();
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((dot - target).abs() < 1e-12, "Q^T Q[{i},{j}]={dot}");
            }
        }
        // R[2, 2] must be ~0 (rank deficient) and R strictly upper triangular
        assert!(r_mat[2 * n + 2].abs() < 1e-11, "R[2,2]={}", r_mat[2 * n + 2]);
        for i in 0..k {
            for j in 0..i {
                assert!(r_mat[i * n + j].abs() < 1e-12);
            }
        }
        // Q R == A
        for i in 0..m {
            for j in 0..n {
                let rec: f64 = (0..k).map(|c| q[i * k + c] * r_mat[c * n + j]).sum();
                assert!((rec - a[i * n + j]).abs() < 1e-11, "QR[{i},{j}]={rec} vs {}", a[i * n + j]);
            }
        }

        // Wide 3x5
        let mw = 3;
        let nw = 5;
        let aw: Vec<f64> = (0..mw * nw)
            .map(|i| ((i as f64 * 0.53).sin()) + ((i * i) as f64 * 0.17).cos())
            .collect();
        let (qw, rw) = qr_reduced_f64(&aw, mw, nw).unwrap();
        for i in 0..mw {
            for j in 0..mw {
                let dot: f64 = (0..mw).map(|row| qw[row * mw + i] * qw[row * mw + j]).sum();
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((dot - target).abs() < 1e-12);
            }
            for j in 0..nw {
                let rec: f64 = (0..mw).map(|c| qw[i * mw + c] * rw[c * nw + j]).sum();
                assert!((rec - aw[i * nw + j]).abs() < 1e-11);
            }
        }
    }

    #[test]
    fn test_thin_svd_reconstruction_and_rank_deficient() {
        for &(m, n, scale) in &[(10usize, 4usize, 1.0f64), (4, 9, 1e-9)] {
            let k = m.min(n);
            let mut a = vec![0.0f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    // Build rank-2 matrix if m == 10 else full rank
                    let val = if m == 10 {
                        let u0 = (r as f64 * 0.4 + 0.1).sin();
                        let u1 = ((r * r) as f64 * 0.2).cos();
                        let v0 = (c as f64 * 0.7).cos();
                        let v1 = (c as f64 * 1.1 + 0.3).sin();
                        (u0 * v0 + 0.5 * u1 * v1) * scale
                    } else {
                        ((r as f64 * 0.71 + c as f64 * 1.13).sin() + ((r + c * c) as f64 * 0.29).cos()) * scale
                    };
                    a[r * n + c] = val;
                }
            }
            let (u, s, vt) = thin_svd_f64(&a, m, n).unwrap();
            assert_eq!(s.len(), k);
            for w in s.windows(2) {
                assert!(w[0] >= w[1] - 1e-15);
            }
            if m == 10 {
                assert!(s[2] < 1e-11 * s[0]);
                assert!(s[3] < 1e-11 * s[0]);
            }
            // U^T U == I_k and Vt Vt^T == I_k
            for i in 0..k {
                for j in 0..k {
                    let dot_u: f64 = (0..m).map(|r| u[r * k + i] * u[r * k + j]).sum();
                    let dot_v: f64 = (0..n).map(|c| vt[i * n + c] * vt[j * n + c]).sum();
                    let target = if i == j { 1.0 } else { 0.0 };
                    assert!((dot_u - target).abs() < 1e-11, "U^T U[{i},{j}]={dot_u}");
                    assert!((dot_v - target).abs() < 1e-11, "Vt Vt^T[{i},{j}]={dot_v}");
                }
            }
            // U diag(S) Vt == A
            for r in 0..m {
                for c in 0..n {
                    let rec: f64 = (0..k).map(|j| u[r * k + j] * s[j] * vt[j * n + c]).sum();
                    assert!((rec - a[r * n + c]).abs() < 1e-10 * scale, "rec={rec} vs {}", a[r * n + c]);
                }
            }
        }
    }

    #[test]
    fn test_sym_eigh_large_240_accuracy_and_speed() {
        let n = 240usize;
        let mut a = vec![0.0f64; n * n];
        for r in 0..n {
            for c in r..n {
                let val = ((r as f64 * 0.37 + c as f64 * 0.61).sin())
                    + 0.5 * (((r * 3 + c * 7) as f64 * 0.13).cos());
                a[r * n + c] = val;
                a[c * n + r] = val;
            }
        }
        let norm_a = a.iter().map(|v| v * v).sum::<f64>().sqrt();
        let (evals, evecs) = sym_eigh_f64(&a, n).unwrap();
        assert_eq!(evals.len(), n);
        for w in evals.windows(2) {
            assert!(w[0] <= w[1] + 1e-12);
        }
        let mm = |x: &[f64], y: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0f64; n * n];
            for r in 0..n {
                for p in 0..n {
                    let xr = x[r * n + p];
                    let yr = &y[p * n..(p + 1) * n];
                    let or = &mut out[r * n..(r + 1) * n];
                    for c in 0..n {
                        or[c] += xr * yr[c];
                    }
                }
            }
            out
        };
        // Check ||V^T V - I||_inf and ||A V - V diag(lam)||_F / ||A||_F
        let av = mm(&a, &evecs);
        let mut res_sq = 0.0f64;
        for r in 0..n {
            for c in 0..n {
                let diff = av[r * n + c] - evecs[r * n + c] * evals[c];
                res_sq += diff * diff;
            }
        }
        let rel_res = res_sq.sqrt() / norm_a.max(1e-12);
        assert!(rel_res < 1e-12, "240x240 sym_eigh rel_res={rel_res}");

        let mut vt = vec![0.0f64; n * n];
        for r in 0..n {
            for c in 0..n {
                vt[c * n + r] = evecs[r * n + c];
            }
        }
        let vtv = mm(&vt, &evecs);
        let mut max_orth = 0.0f64;
        for r in 0..n {
            for c in 0..n {
                let target = if r == c { 1.0 } else { 0.0 };
                max_orth = max_orth.max((vtv[r * n + c] - target).abs());
            }
        }
        assert!(max_orth < 1e-12, "240x240 sym_eigh max_orth={max_orth}");
    }
}
