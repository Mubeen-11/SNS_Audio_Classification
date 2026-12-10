% run_phase9.m
% Executes Phase 9: trains candidate MLPs on cached features, selects best
% validation model, plots training curve, saves model to models/, and tests classifyAudio.

clear; clc; close all;

scriptDir   = fileparts(mfilename('fullpath'));
projectRoot = fileparts(scriptDir);
addpath(scriptDir);

cfg     = config();
filters = designFilters(cfg.fs);

resDir = fullfile(projectRoot, 'results');
modDir = fullfile(projectRoot, 'models');
if ~isfolder(resDir), mkdir(resDir); end
if ~isfolder(modDir), mkdir(modDir); end

load(fullfile(projectRoot, 'data', 'features_cache.mat'), ...
    'XtrainNorm', 'Ytrain', 'XvalNorm', 'Yval', 'mu', 'sg');
load(fullfile(projectRoot, 'data', 'manifest_splits.mat'), 'Tval');

fprintf('=== Phase 9 Neural Network Training & Architecture Search ===\n');
[bestNet, bestInfo, archTable] = trainNN(XtrainNorm, Ytrain, XvalNorm, Yval, {[16], [32 16], [64 32]});

fprintf('\nSelected Best Model: %s (Val Acc: %.2f%%)\n', bestInfo.architecture, bestInfo.valAcc);
assert(bestInfo.valAcc > 60, 'Validation accuracy unexpectedly low; check features/scaling!');

% Plot Training & Validation Cross-Entropy Curve for the Report
tr  = bestInfo.trainRecord;
fig = figure('Name', 'Phase 9: MLP Training Curve', 'Position', [100 100 850 420]);
semilogy(tr.epoch, tr.perf, 'b-', 'LineWidth', 1.6); hold on;
semilogy(tr.epoch, tr.vperf, 'r--', 'LineWidth', 1.6);
xline(tr.best_epoch, 'k-.', sprintf('Best Epoch (%d)', tr.best_epoch), 'LabelVerticalAlignment', 'bottom');
xlabel('Epoch'); ylabel('Cross-Entropy Loss (log scale)');
title(sprintf('MLP Training vs. Validation Loss — Architecture %s', bestInfo.architecture));
legend('Training Loss', 'Validation Loss', 'Location', 'NorthEast');
grid on;

saveas(fig, fullfile(resDir, 'phase9_training_curve.png'));

% Save trained network, scaling parameters, and architecture summary
modelFile = fullfile(modDir, 'trained_audio_nn.mat');
save(modelFile, 'bestNet', 'bestInfo', 'archTable', 'mu', 'sg', 'cfg');
fprintf('Saved trained model & scaler to: %s\n', modelFile);

% Smoke-test classifyAudio on one Validation file per class
fprintf('\n--- Single-Clip Inference Smoke Test (classifyAudio) ---\n');
for c = 1:3
    idx = find(Tval.label == c, 1, 'first');
    [predLbl, conf, probs] = classifyAudio(Tval.filepath{idx}, bestNet, mu, sg, cfg, filters);
    fprintf('True: %-6s | Pred: %-6s (Conf: %5.1f%%) | Probs [S, M, N]: [%.2f, %.2f, %.2f]\n', ...
        cfg.classes{c}, predLbl, conf*100, probs(1), probs(2), probs(3));
end