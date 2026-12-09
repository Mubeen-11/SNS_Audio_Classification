function y = pitchShift(x, fs, nSemitones)
% pitchShift Shifts signal pitch by nSemitones while preserving original duration.
%
% Inputs:
%   x          - 1D audio signal vector
%   fs         - Sampling rate in Hz (kept for uniform augmentation interface)
%   nSemitones - Pitch shift in semitones (+ raises pitch; - lowers pitch)
%
% Output:
%   y          - Pitch-shifted 1D column vector of exact length numel(x)
    if nargin < 2 || isempty(fs)
        fs = 16000; %#ok<NASGU>
    end
   
    if nargin < 3 || isempty(nSemitones) || nSemitones == 0
        y = x(:);
        return;
    end

    x = x(:);
    N = numel(x);
    alpha = 2^(nSemitones / 12);

    % 1. Time-stretch by alpha (changes duration, keeps pitch)
    xs = timeStretchPV(x, alpha, 1024, 256);

    % 2. Resample at step alpha via linear interpolation (restores duration, shifts pitch)
    t = (0 : N - 1)' * alpha;
    t = t(t <= numel(xs) - 1);
    y = interp1((0 : numel(xs) - 1)', xs, t, 'linear');

    % 3. Pad or trim to exact input length N
    if numel(y) < N
        y(end+1 : N, 1) = 0;
    else
        y = y(1:N);
    end
end