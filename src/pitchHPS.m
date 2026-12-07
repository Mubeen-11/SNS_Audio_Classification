function [f0, voiced] = pitchHPS(fr, fs, fmin, fmax)
% pitchHPS Estimates fundamental frequency (F0) of a single frame using
% Harmonic Product Spectrum (HPS).

    if nargin < 2 || isempty(fs)
        cfg = config();
        fs = cfg.fs;
    end
    if nargin < 3 || isempty(fmin)
        cfg = config();
        fmin = cfg.fmin;
    end
    if nargin < 4 || isempty(fmax)
        cfg = config();
        fmax = cfg.fmax;
    end

    fr = fr(:);

    % 1. High-resolution single-sided magnitude spectrum (4096-point FFT)
    nfft = 4096;
    S    = abs(fft(fr, nfft));
    S    = S(1 : nfft/2 + 1);

    % 2. Downsample and multiply H = 3 harmonic spectra using 0-based bin alignment
    H    = 3;
    n    = floor((numel(S) - 1) / H) + 1;
    idx0 = (0 : n-1)';
    hps  = S(idx0 + 1);
    for h = 2:H
        hps = hps .* S(h * idx0 + 1);
    end

    % 3. Restrict search to valid pitch range [fmin, fmax]
    f    = idx0 * fs / nfft;
    mask = (f >= fmin) & (f <= fmax);

    hpsBand = hps(mask);
    fBand   = f(mask);

    % 4. Peak detection and prominence-based voicing decision
    [pk, idx] = max(hpsBand);
    voiced = (pk > 10 * median(hpsBand + eps)) && (max(abs(fr)) > 1e-4);

    if voiced
        f0 = fBand(idx);
    else
        f0 = 0;
    end
end