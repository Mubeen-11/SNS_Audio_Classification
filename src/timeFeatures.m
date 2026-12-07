function feat = timeFeatures(frames)
% timeFeatures Computes time-domain summary statistics across frames.
%
% Input:
%   frames - Matrix of size [frameLen x nFrames] from frameSignal
%            (recommended: unwindowed frames, applyWin = false)
%
% Output:
%   feat   - 1x6 row vector: [meanE, stdE, meanRMS, stdRMS, meanZCR, stdZCR]

    [frameLen, ~] = size(frames);

    % 1. Short-time Energy and RMS per frame
    E   = sum(frames.^2, 1);
    RMS = sqrt(mean(frames.^2, 1));

    % 2. Zero-Crossing Rate per frame (replace exact zeros in sign() with +1)
    s = sign(frames);
    s(s == 0) = 1;
    ZCR = sum(abs(diff(s, 1, 1)), 1) / (2 * (frameLen - 1));

    % 3. Aggregate mean and standard deviation across all frames
    feat = [mean(E), std(E), mean(RMS), std(RMS), mean(ZCR), std(ZCR)];
end