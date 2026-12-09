function [f0, voiced] = pitchACF(fr, fs, fmin, fmax)
% pitchACF Estimates fundamental frequency (F0) of a single frame using
% normalized autocorrelation.
%
% Inputs:
%   fr     - 1D column vector for one frame (e.g. 640 samples = 40 ms)
%   fs     - Sampling rate in Hz (optional; defaults to cfg.fs = 16000)
%   fmin   - Minimum pitch frequency in Hz (optional; defaults to cfg.fmin = 60)
%   fmax   - Maximum pitch frequency in Hz (optional; defaults to cfg.fmax = 500)
%
% Outputs:
%   f0     - Estimated fundamental frequency in Hz (0 if unvoiced)
%   voiced - Logical flag (true if normalized ACF peak > 0.30)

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

    % 1. Normalized autocorrelation (keeps non-negative lags; index 1 = lag 0)
    [r, lags] = xcorr(fr, 'coeff');
    r = r(lags >= 0);

    % 2. Convert pitch bounds [fmin, fmax] into lag bounds [lo, hi] in samples
    lo = max(1, floor(fs / fmax));
    hi = min(numel(r) - 1, ceil(fs / fmin));

    % 3. Search for highest correlation peak inside valid pitch lag window
    [pk, idx] = max(r(lo+1 : hi+1));
    tau = lo + idx - 1;

    % 4. Voicing decision and lag-to-frequency conversion
    voiced = (pk > 0.30) && isfinite(pk) && (max(abs(fr)) > 1e-3);
    if voiced
        f0 = fs / tau;
    else
        f0 = 0;
    end
end