function [mfccMat, deltaMat, feat] = computeMFCC(frames, fs, nCoef, nFilt, nfft)
% computeMFCC Extracts static MFCCs, first-order Delta-MFCCs, and clip-level
% mean/std summary features (1x52 row vector when nCoef = 13).
%
% Inputs:
%   frames   - Windowed frame matrix of size [frameLen x nFrames] (e.g., 400 x 298)
%   fs       - Sampling rate in Hz (optional; defaults to cfg.fs = 16000)
%   nCoef    - Number of cepstral coefficients to retain (default: 13)
%   nFilt    - Number of Mel filterbank channels (default: 26)
%   nfft     - FFT size (default: 512)
%
% Outputs:
%   mfccMat  - [nCoef x nFrames] matrix of static MFCC trajectories
%   deltaMat - [nCoef x nFrames] matrix of frame-to-frame Delta-MFCC trajectories
%   feat     - 1 x (4*nCoef) row vector: [meanMFCC, stdMFCC, meanDelta, stdDelta]

    if nargin < 2 || isempty(fs)
        cfg = config();
        fs  = cfg.fs;
    end
    if nargin < 3 || isempty(nCoef), nCoef = 13;  end
    if nargin < 4 || isempty(nFilt), nFilt = 26;  end
    if nargin < 5 || isempty(nfft),  nfft  = 512; end

    % 1. One-sided power spectrum of windowed frames
    P = abs(fft(frames, nfft, 1)).^2 / nfft;
    P = P(1 : nfft/2 + 1, :);

    % 2. Apply triangular Mel filterbank, log compression, and DCT
    fb = melFilterbank(nFilt, nfft, fs);
    M  = fb * P;
    L  = log(M + eps);
    D  = dct(L); % Operates along columns (Signal Processing Toolbox)

    mfccMat = D(1:nCoef, :);

    % 3. First-order Delta coefficients across frames (pad first column)
    deltaMat = [zeros(nCoef, 1), diff(mfccMat, 1, 2)];

    % 4. Summarize each coefficient by mean and std across frames
    feat = [mean(mfccMat, 2)', std(mfccMat, 0, 2)', ...
            mean(deltaMat, 2)', std(deltaMat, 0, 2)'];
end