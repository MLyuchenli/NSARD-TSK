function [predLabels, scoreMat] = predictQHOTSKARD(model, Xtest)
% PREDICTQHOTSKARD  Predict with a QHO-TSK subclassifier.
%
% Uses model.predictWeights, which is the DESIRED part U_q for an ARD
% subclassifier (q < Q) and the consequent P_Q for the ANL last subclassifier.
% scoreMat columns are aligned to model.classes.
%
%   predLabels : Nt x 1 indices into model.classes (argmax of the raw scores).
%   scoreMat   : Nt x C raw subclassifier outputs.

    Phi      = buildQHOFeatures(Xtest, model.centers, model.sigma, model.Drands);
    scoreMat = Phi * model.predictWeights;     % Nt x C
    [~, predLabels] = max(scoreMat, [], 2);    % index into model.classes
end
