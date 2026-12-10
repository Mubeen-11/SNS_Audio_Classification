function [metricsTable, cm, overallAcc] = evalClean(net, XtestNorm, Ytest, classNames)
% evalClean Evaluates the trained network on the clean test split and computes
% confusion matrix, overall accuracy, and per-class Precision, Recall, and F1.
%
% Inputs:
%   net        - Trained MATLAB patternnet model from trainNN
%   XtestNorm  - [nTest x 69] Z-score normalized test features
%   Ytest      - [nTest x 1] ground-truth test labels (1 = Speech, 2 = Music, 3 = Noise)
%   classNames - Cell array of class names (default: {'Speech', 'Music', 'Noise'})
%
% Outputs:
%   metricsTable - Summary MATLAB table with Support, PrecisionPct, RecallPct, F1Pct
%   cm           - [3 x 3] confusion matrix (rows = True class, cols = Predicted class)
%   overallAcc   - Scalar overall test accuracy percentage in [0, 100]

    if nargin < 4 || isempty(classNames)
        classNames = {'Speech', 'Music', 'Noise'};
    end

    % Forward pass on held-out test set
    scores = net(XtestNorm');
    Ypred  = vec2ind(scores)';
    Ytrue  = Ytest(:);

    overallAcc = mean(Ypred == Ytrue) * 100;
    cm         = confusionmat(Ytrue, Ypred, 'Order', [1 2 3]);

    nClasses  = numel(classNames);
    precision = zeros(nClasses, 1);
    recall    = zeros(nClasses, 1);
    f1        = zeros(nClasses, 1);
    support   = sum(cm, 2);

    for c = 1:nClasses
        tp = cm(c, c);
        fp = sum(cm(:, c)) - tp;
        fn = sum(cm(c, :)) - tp;

        precision(c) = tp / max(tp + fp, eps);
        recall(c)    = tp / max(tp + fn, eps);
        f1(c)        = 2 * precision(c) * recall(c) / max(precision(c) + recall(c), eps);
    end

    metricsTable = table(classNames(:), support, precision * 100, recall * 100, f1 * 100, ...
        'VariableNames', {'Class', 'Support', 'PrecisionPct', 'RecallPct', 'F1Pct'});
end