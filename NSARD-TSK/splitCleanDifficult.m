function [cleanLocal, diffLocal] = splitCleanDifficult(mdl, X, Y, epsilon, classes)
% SPLITCLEANDIFFICULT  Separate clean data from difficult data for an ARD
% subclassifier (paper Section III-A / Remark 3), using the QUANTILE reading
% of epsilon.
%
% Clean = the correctly-classified samples whose regression residual
%         ||ybar - y||_2 is in the lowest `epsilon` fraction (quantile) among
%         all correctly-classified samples. Here y is the raw output of the
%         resultant structure R_q (the desired part U), clipped to [0,1] for
%         its probabilistic meaning.
% Difficult = everything else: misclassified samples PLUS the correctly
%         classified ones with relatively large residual.
%
% epsilon in (0,1] is the proportion retained as clean. Paper Remark 3:
% "epsilon controls the proportion of high-confidence samples retained as
% clean data" (~0.6-0.8). Unlike an absolute residual threshold, this quantile
% reading is invariant to the scale of the raw scores, so the separation is
% reproducible instead of swinging with the random antecedents.

    Y = Y(:);
    N = numel(Y);

    [predIdx, score] = predictQHOTSKARD(mdl, X);     % score columns ~ mdl.classes
    predLabel = mdl.classes(predIdx);

    C   = numel(classes);
    Yoh = zeros(N, C);
    for i = 1:C
        Yoh(Y == classes(i), i) = 1;
    end

    y   = min(max(score, 0), 1);                     % clip to [0,1] (probabilistic)
    err = sqrt(sum((Yoh - y).^2, 2));                % residual per sample
    correct = (predLabel == Y);

    correctIdx = find(correct);
    if isempty(correctIdx)
        cleanLocal = [];
        diffLocal  = (1:N).';
        return;
    end

    [~, ord]   = sort(err(correctIdx), 'ascend');    % cleanest correct samples first
    nKeep      = max(1, round(epsilon * numel(correctIdx)));
    cleanLocal = sort(correctIdx(ord(1:nKeep)));

    isClean = false(N, 1);
    isClean(cleanLocal) = true;
    diffLocal = find(~isClean);
end
