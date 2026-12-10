% benchPitch.m
% Section 3 Experiment: Benchmarks pitchACF, pitchCepstrum, and pitchHPS on
% (a) synthetic harmonic signals across SNRs and (b) real Speech test clips.

clear; clc; close all;

scriptDir   = fileparts(mfilename('fullpath'));
projectRoot = fileparts(scriptDir);
addpath(scriptDir);

cfg     = config();
filters = designFilters(cfg.fs);

resDir = fullfile(projectRoot, 'results');
if ~isfolder(resDir), mkdir(resDir); end

methods  = {'acf', 'cepstrum', 'hps'};
snrList  = [Inf, 20, 10, 5, 0]; % Inf = Clean
snrNames = {'Clean', '20 dB', '10 dB', '5 dB', '0 dB'};

%% Part A: Synthetic Ground-Truth Harmonic Signal Across SNRs
t      = (0 : cfg.numSamples-1)' / cfg.fs;
f0True = 145; % Hz (mid-range human voice)
xCleanSynth = 1.0*sin(2*pi*f0True*t) + 0.6*sin(2*pi*2*f0True*t) + ...
              0.3*sin(2*pi*3*f0True*t) + 0.15*sin(2*pi*4*f0True*t);
xCleanSynth = xCleanSynth / max(abs(xCleanSynth));

errPctMat = zeros(numel(methods), numel(snrList));
voicedMat = zeros(numel(methods), numel(snrList));
runtimeMs = zeros(numel(methods), 1);

rng(42);
for s = 1:numel(snrList)
    if isinf(snrList(s))
        xSig = xCleanSynth;
    else
        % Add AWGN at target SNR
        w = randn(size(xCleanSynth));
        w = w * sqrt(mean(xCleanSynth.^2) / (10^(snrList(s)/10) * mean(w.^2)));
        xSig = preprocess(xCleanSynth + w, cfg.fs, 'bp', filters);
    end

    fr40 = frameSignal(xSig, cfg.fs, cfg.pitchFrameMs, cfg.hopMs, true);

    for m = 1:numel(methods)
        tStart = tic;
        [f0C, vF] = pitchTrack(fr40, cfg.fs, methods{m}, cfg.fmin, cfg.fmax);
        elapsed = toc(tStart) * 1000;

        if s == 1
            runtimeMs(m) = elapsed;
        end

        voicedMat(m, s) = mean(vF) * 100;
        if any(vF)
            errPctMat(m, s) = mean(abs(f0C(vF) - f0True) / f0True) * 100;
        else
            errPctMat(m, s) = NaN;
        end
    end
end

% Save synthetic benchmark table & Error vs SNR figure
benchTable = array2table(errPctMat, 'RowNames', upper(methods), ...
    'VariableNames', {'Err_Clean', 'Err_20dB', 'Err_10dB', 'Err_5dB', 'Err_0dB'});
benchTable.RuntimeMsPerClip = runtimeMs;

disp('=== Pitch Detector Benchmark (Synthetic F0 = 145 Hz) ===');
disp(benchTable);
writetable(benchTable, fullfile(resDir, 'exp_pitch_benchmark.csv'), 'WriteRowNames', true);

fig = figure('Name', 'Pitch Detector Error vs SNR', 'Position', [100 100 840 430]);
plot(1:numel(snrList), errPctMat', 'o-', 'LineWidth', 1.8, 'MarkerSize', 7);
set(gca, 'XTick', 1:numel(snrList), 'XTickLabel', snrNames);
xlabel('Condition / SNR'); ylabel('Mean Pitch Estimation Error (%)');
title('Pitch Detection Error Across SNR: ACF vs. Cepstrum vs. HPS');
legend('ACF (Time-Domain)', 'Cepstrum (Quefrency)', 'HPS (Harmonic Product)', 'Location', 'NorthWest');
grid on;
saveas(fig, fullfile(resDir, 'exp_pitch_benchmark.png'));

%% Part B: Pairwise Method Agreement on 30 Real Speech Clips
load(fullfile(projectRoot, 'data', 'manifest_splits.mat'), 'Ttest');
spIdx = find(Ttest.label == 1, 30, 'first');

agree_AC_CEP = zeros(numel(spIdx), 1);
agree_AC_HPS = zeros(numel(spIdx), 1);

for k = 1:numel(spIdx)
    xSp  = preprocess(loadAudio(Ttest.filepath{spIdx(k)}, cfg), cfg.fs, 'bp', filters);
    fr40 = frameSignal(xSp, cfg.fs, cfg.pitchFrameMs, cfg.hopMs, true);

    [fA, vA] = pitchTrack(fr40, cfg.fs, 'acf',      cfg.fmin, cfg.fmax);
    [fC, vC] = pitchTrack(fr40, cfg.fs, 'cepstrum', cfg.fmin, cfg.fmax);
    [fH, vH] = pitchTrack(fr40, cfg.fs, 'hps',      cfg.fmin, cfg.fmax);

    bothAC = vA & vC;
    if any(bothAC)
        agree_AC_CEP(k) = mean(abs(fA(bothAC) - fC(bothAC)) ./ fA(bothAC) < 0.05) * 100;
    end
    bothAH = vA & vH;
    if any(bothAH)
        agree_AC_HPS(k) = mean(abs(fA(bothAH) - fH(bothAH)) ./ fA(bothAH) < 0.05) * 100;
    end
end

fprintf('Real Speech Frame Agreement (<5%% diff): ACF vs Cepstrum = %.1f%% | ACF vs HPS = %.1f%%\n', ...
    mean(agree_AC_CEP), mean(agree_AC_HPS));