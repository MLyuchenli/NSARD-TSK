function [predLabels, aggScores] = predictStackingQHOTSK(stackingModel, Xtest)
% PREDICTSTACKINGQHOTSK  Predict with a trained NSARD-TSK model.
%
% When an aggregator is present, the final score for class c is the ridge
% linear combination of every subclassifier's class-c output (eq. (21)):
%       aggScore(:,c) = sum_j  Y_j(:,c) * W(j,c).
% Otherwise the single (last) subclassifier is used directly.
%
%   predLabels : Nt x 1 predicted class labels (values from stackingModel.classes).
%   aggScores  : Nt x C aggregated scores.

    baseModels = stackingModel.baseModels;
    Q          = stackingModel.Q;
    classes    = stackingModel.classes;
    C          = numel(classes);
    Nt         = size(Xtest, 1);

    if Q == 1 || ~isfield(stackingModel,'aggregatorWeights') ...
              || isempty(stackingModel.aggregatorWeights)
        [predIdx, aggScores] = predictQHOTSKARD(baseModels{1}, Xtest);
        predLabels = classes(predIdx);
        return;
    end

    W         = stackingModel.aggregatorWeights;     % Q x C
    aggScores = zeros(Nt, C);
    for j = 1:Q
        [~, sj] = predictQHOTSKARD(baseModels{j}, Xtest);   % Nt x C
        for c = 1:C
            aggScores(:, c) = aggScores(:, c) + sj(:, c) * W(j, c);
        end
    end

    [~, idx]   = max(aggScores, [], 2);
    predLabels = classes(idx);
end
