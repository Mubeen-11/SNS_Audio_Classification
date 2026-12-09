function y = timeStretchPV(x, alpha, nfft, hopA)
% timeStretchPV Time-stretches a 1D signal by factor alpha without altering
% pitch using a phase vocoder (STFT -> phase propagation -> overlap-add).
%
% Inputs:
%   x     - 1D audio signal vector
%   alpha - Time-stretch ratio (> 1 slows down / lengthens; < 1 speeds up / shortens)
%   nfft  - STFT window and FFT size (default: 1024)
%   hopA  - Analysis hop size in samples (default: 256)
%
% Output:
%   y     - Time-stretched 1D column vector (approximate length alpha * numel(x))

    if nargin < 3 || isempty(nfft), nfft = 1024; end
    if nargin < 4 || isempty(hopA), hopA = 256;  end

    x = x(:);
    if numel(x) < nfft
        x = [x; zeros(nfft - numel(x), 1)];
    end

    win  = hann(nfft, 'periodic');
    hopS = max(1, round(hopA * alpha));

    nFr = floor((numel(x) - nfft) / hopA) + 1;
    nb  = nfft / 2 + 1;

    % 1. Analysis STFT (one-sided)
    X = zeros(nb, nFr);
    for k = 1:nFr
        idx     = (k - 1) * hopA + (1:nfft);
        F       = fft(win .* x(idx), nfft);
        X(:, k) = F(1:nb);
    end

    % 2. Phase propagation using instantaneous frequency deviation
    om  = 2 * pi * hopA * (0:nb-1)' / nfft; % Expected phase advance per hop
    phi = angle(X(:, 1));
    Y   = X;

    for k = 2:nFr
        d       = angle(X(:, k)) - angle(X(:, k-1)) - om;
        d       = d - 2 * pi * round(d / (2 * pi)); % Wrap phase deviation to [-pi, pi]
        phi     = phi + (om + d) * (hopS / hopA);
        Y(:, k) = abs(X(:, k)) .* exp(1j * phi);
    end

    % 3. Synthesis overlap-add using symmetric IFFT
    L = (nFr - 1) * hopS + nfft;
    y = zeros(L, 1);
    w = zeros(L, 1);

    for k = 1:nFr
        idx    = (k - 1) * hopS + (1:nfft);
        frameY = ifft(Y(:, k), nfft, 'symmetric');
        y(idx) = y(idx) + win .* frameY;
        w(idx) = w(idx) + win.^2;
    end

    y = y ./ max(w, 1e-3);
end