function fb = melFilterbank(nFilt, nfft, fs)
% melFilterbank Builds a triangular Mel-spaced filterbank matrix [nFilt x (nfft/2 + 1)].
%
% Inputs:
%   nFilt - Number of triangular Mel filters (optional; defaults to cfg.nMelFilters = 26)
%   nfft  - FFT size (optional; defaults to cfg.nfft = 512)
%   fs    - Sampling frequency in Hz (optional; defaults to cfg.fs = 16000)
%
% Output:
%   fb    - Filterbank weight matrix of size [nFilt x (nfft/2 + 1)]

    if nargin < 1 || isempty(nFilt)
        cfg   = config();
        nFilt = cfg.nMelFilters;
    end
    if nargin < 2 || isempty(nfft)
        cfg  = config();
        nfft = cfg.nfft;
    end
    if nargin < 3 || isempty(fs)
        cfg = config();
        fs  = cfg.fs;
    end

    hz2mel = @(f) 2595 * log10(1 + f / 700);
    mel2hz = @(m) 700 * (10.^(m / 2595) - 1);

    % nFilt + 2 equally spaced edge frequencies in Mel domain from 0 to Nyquist
    melPts = linspace(hz2mel(0), hz2mel(fs / 2), nFilt + 2);
    fp     = mel2hz(melPts);

    % One-sided FFT bin frequencies (Hz)
    f  = (0 : nfft/2) * fs / nfft;
    fb = zeros(nFilt, nfft/2 + 1);

    for m = 1:nFilt
        up = (f - fp(m)) / (fp(m+1) - fp(m));
        dn = (fp(m+2) - f) / (fp(m+2) - fp(m+1));
        fb(m, :) = max(0, min(up, dn));
    end
end