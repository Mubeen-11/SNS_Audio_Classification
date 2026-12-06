function frames = frameSignal(x, fs, frameMs, hopMs, applyWin)
% frameSignal Slices a 1D signal into overlapping windowed frames.
%
% Inputs:
%   x        - 1D column vector (e.g., 48000x1 from preprocess)
%   fs       - Sampling frequency in Hz (optional; defaults to cfg.fs = 16000)
%   frameMs  - Frame length in milliseconds (optional; e.g., 25 or 40)
%   hopMs    - Hop / step size in milliseconds (optional; e.g., 10)
%   applyWin - Logical flag to apply Hamming window (default: true)
%
% Output:
%   frames   - Matrix of size [frameLen x nFrames]

    if nargin < 2 || isempty(fs)
        cfg = config();
        fs = cfg.fs;
    end
    if nargin < 3 || isempty(frameMs)
        cfg = config();
        frameMs = cfg.frameMs;
    end
    if nargin < 4 || isempty(hopMs)
        cfg = config();
        hopMs = cfg.hopMs;
    end
    if nargin < 5 || isempty(applyWin)
        applyWin = true;
    end

    x = x(:);
    N = numel(x);

    frameLen = round(fs * frameMs / 1000);
    hop      = round(fs * hopMs / 1000);
    nFrames  = 1 + floor((N - frameLen) / hop);

    frames = zeros(frameLen, nFrames);
    for k = 1:nFrames
        startIdx     = (k - 1) * hop + 1;
        frames(:, k) = x(startIdx : startIdx + frameLen - 1);
    end

    if applyWin
        win    = hamming(frameLen);
        frames = frames .* win; % Implicit column-wise multiplication
    end
end