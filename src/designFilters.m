function filters = designFilters(fs)
% designFilters Designs 4th-order Butterworth IIR filters for preprocessing
% and the Section 3 filter comparison study.
%
% Input:
%   fs      - Sampling rate in Hz (optional; defaults to cfg.fs = 16000)
%
% Output:
%   filters - Struct containing .bp, .lp, and .hp filter coefficients (.b, .a)

    if nargin < 1 || isempty(fs)
        cfg = config();
        fs = cfg.fs;
    end
    nyq = fs / 2; % 8000 Hz Nyquist frequency

    % 1. Band-Pass Filter (80 Hz - 7000 Hz) -> Default preprocessing filter
    [filters.bp.b, filters.bp.a] = butter(4, [80 7000] / nyq, 'bandpass');

    % 2. Low-Pass Filter (cutoff 3500 Hz) -> For Section 3 Filter Study
    [filters.lp.b, filters.lp.a] = butter(4, 3500 / nyq, 'low');

    % 3. High-Pass Filter (cutoff 300 Hz) -> For Section 3 Filter Study
    [filters.hp.b, filters.hp.a] = butter(4, 300 / nyq, 'high');
end