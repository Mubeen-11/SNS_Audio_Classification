% run_phase10.m
% Executes Phase 10: evaluates trained MLP on clean held-out XtestNorm,
% generates confusion matrix chart, prints per-class metrics, and inspects errors.

clear; clc; close all;

scriptDir   = fileparts(mfilename('fullpath'));
projectRoot = fileparts(scriptDir);
addpath(scriptDir);

cfg = config();
resDir = fullfile(projectRoot, 'results');
if ~isfolder(resDir), mkdir(resDir); end

load(fullfile(projectRoot, 'data', 'features_cache.mat'), 'XtestNorm', 'Ytest');
load(fullfile(projectRoot, 'data', 'manifest_splits.mat'), 'Ttest');
load(fullfile(projectRoot, 'models', 'trained_audio_nn.mat'), 'bestNet', 'bestInfo');

fprintf('=== Phase 10 Clean Test Set Evaluation ===\n');
fprintf('Loaded Model Architecture: %s\n\n', bestInfo.architecture);

[metricsTable, cm, overallAcc] = evalClean(bestNet, XtestNorm, Ytest, cfg.classes);

fprintf('Overall Clean Test Accuracy: %.2f%% (%d / %d clips)\n\n', ...
    overallAcc, sum(diag(cm)), numel(Ytest));
disp(metricsTable);

% Save metrics table to results/ for easy pasting into the report
writetable(metricsTable, fullfile(resDir, 'phase10_clean_metrics.csv'));

% Plot and save Confusion Matrix
fig = figure('Name', 'Phase 10: Clean Test Confusion Matrix', 'Position', [120 120 680 560]);
cc = confusionchart(cm, cfg.classes, ...
    'RowSummary', 'row-normalized', ...
    'ColumnSummary', 'column-normalized');
cc.Title = sprintf('Clean Test Confusion Matrix (Overall Accuracy: %.2f%%)', overallAcc);
saveas(fig, fullfile(resDir, 'phase10_confusion_matrix.png'));

% Error analysis: show which subClasses were misclassified most often
Ypred = vec2ind(bestNet(XtestNorm'))';
errMask = (Ypred ~= Ytest);
if any(errMask)
    fprintf('--- Misclassification Breakdown by Subclass ---\n');
    errSub = Ttest.subClass(errMask);
    [uSub, ~, idx] = unique(errSub);
    counts = accumarray(idx, 1);
    [counts, order] = sort(counts, 'descend');
    for k = 1:numel(order)
        fprintf('  %-18s : %d errors\n', uSub{order(k)}, counts(k));
    end
end

fprintf('\nPhase 10 complete! Saved confusion matrix and CSV metrics to results/.\n');