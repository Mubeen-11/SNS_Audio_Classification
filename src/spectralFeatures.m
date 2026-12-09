function feat = spectralFeatures(frames, fs, nfft)
% spectralFeatures Extracts Spectral Centroid, Rolloff, Flux, and Flatness
% summarized by mean and std across frames (1x8 row vector).
%
% Inputs:
%   frames - Windowed frame matrix of size [frameLen x nFrames] (e.g., 400 x 298)
%   fs     - Sampling rate in Hz (optional; defaults to cfg.fs = 16000)
%   nfft   - FFT size (optional; defaults to cfg.nfft = 512)
%
% Output:
%   feat   - 1x8 row vector: [meanCent, stdCent, meanRoll, stdRoll, ...
%                            meanFlux, stdFlux, meanFlat, stdFlat]

    if nargin < 2 || isempty(fs)
        cfg = config();
        fs  = cfg.fs;
    end
    if nargin < 3 || isempty(nfft)
        cfg  = config();
        nfft = cfg.nfft;
    end

    S = abs(fft(frames, nfft, 1));
    S = S(1 : nfft/2 + 1, :); % One-sided magnitude spectrum [nBins x nFrames]
    P = S.^2;                 % Power spectrum

    f = (0 : nfft/2)' * fs / nfft;

    % 1. Spectral Centroid (Hz)
    sumS     = sum(S, 1) + eps;
    centroid = sum(f .* S, 1) ./ sumS;

    % 2. Spectral Rolloff (85% cumulative magnitude threshold, Hz)
    cumS    = cumsum(S, 1);
    thresh  = 0.85 * sumS;
    nFrames = size(S, 2);
    rolloff = zeros(1, nFrames);
    for k = 1:nFrames
        idx = find(cumS(:, k) >= thresh(k), 1, 'first');
        if isempty(idx)
            rolloff(k) = f(end);
        else
            rolloff(k) = f(idx);
        end
    end

    % 3. Spectral Flux (L2 norm of frame-to-frame normalized spectrum difference)
    S_norm = S ./ sumS;
    flux   = [0, sqrt(sum(diff(S_norm, 1, 2).^2, 1))];

    % 4. Spectral Flatness (geometric mean / arithmetic mean of power spectrum)
    geoMean   = exp(mean(log(P + eps), 1));
    arithMean = mean(P, 1) + eps;
    flatness  = geoMean ./ arithMean;

    feat = [mean(centroid), std(centroid), ...
            mean(rolloff),  std(rolloff), ...
            mean(flux),     std(flux), ...
            mean(flatness), std(flatness)];
end