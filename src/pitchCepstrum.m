function [f0, voiced] = pitchCepstrum(fr, fs, fmin, fmax)
% pitchCepstrum Estimates fundamental frequency (F0) of a single frame using
% the real cepstrum.
%
% Inputs:
%   fr     - 1D column vector for one frame (e.g. 640 samples = 40 ms)
%   fs     - Sampling rate in Hz (optional; defaults to cfg.fs = 16000)
%   fmin   - Minimum pitch frequency in Hz (optional; defaults to cfg.fmin = 60)
%   fmax   - Maximum pitch frequency in Hz (optional; defaults to cfg.fmax = 500)
%
% Outputs:
%   f0     - Estimated fundamental frequency in Hz (0 if unvoiced)
%   voiced - Logical flag (true if cepstral peak prominence > 0.04)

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

    % 1. Compute real cepstrum with zero-padding to avoid circular wraparound
    nfft = 4096;
    S    = abs(fft(fr, nfft));
    c    = real(ifft(log(max(S, 1e-4 * max(S) + eps))));

    % 2. Convert pitch bounds [fmin, fmax] into quefrency bounds [lo, hi] in samples
    lo = max(1, floor(fs / fmax));
    hi = min(floor(nfft/2) - 1, ceil(fs / fmin));

    % 3. Search for dominant cepstral peak inside valid pitch quefrency range
    qRange    = lo:hi;
    [pk, idx] = max(c(qRange + 1));
    qPeak     = qRange(idx);

    % 4. Voicing decision: peak prominence above local baseline
    localMean = mean(c(qRange + 1));
    voiced    = ((pk - localMean) > 0.04) && isfinite(pk) && (max(abs(fr)) > 1e-4);

    if voiced
        f0 = fs / qPeak;
    else
        f0 = 0;
    end
end