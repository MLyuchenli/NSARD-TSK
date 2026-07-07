function runTests()
% Self-contained test suite for NSARD-TSK (synthetic data; no external files).
% Each check uses assert, so a failure aborts with a clear message; on success
% it prints "ALL TESTS PASSED".
    rng(0);
    fprintf('Running NSARD-TSK tests...\n');

    % ---- 1. QHO feature map + ARD base learning ----
    N = 80; D = 5; C = 3; X = rand(N,D); Y = randi(C,N,1);
    o = struct('seed',1,'learningRate',1e-2,'numEpochs',100,'order',2, ...
               'sigma',1.0,'pi',1e-2,'classes',(1:C)');
    m = fitQHOTSKARD(X, Y, 10, o);
    assert(isequal(size(m.U), [10*3, C]), 'ARD: U size');
    assert(norm(m.U,'fro') > 0 && norm(m.V,'fro') > 0, 'ARD: U and V must both train');
    [lab, sc] = predictQHOTSKARD(m, X);
    assert(isequal(size(sc),[N,C]) && isequal(size(lab),[N,1]), 'ARD: predict shapes');
    m0 = fitQHOTSKARD(X, Y, 10, setfield(o,'order',0)); %#ok<*SFLD>
    [~, s0] = predictQHOTSKARD(m0, X);
    assert(isequal(size(s0),[N,C]), 'ARD: order-0 path');
    fprintf('  [ok] QHO feature map + ARD learning (U and V both active)\n');

    % ---- 2. ANL last subclassifier ----
    for a = [0 0.3 0.7]
        ma = fitQHOTSKANL(X, Y, 10, setfield(o,'alpha',a));
        assert(strcmp(ma.type,'ANL') && isequal(ma.predictWeights, ma.P), 'ANL: pack');
    end
    bad = false;
    try, fitQHOTSKANL(X, Y, 10, setfield(o,'alpha',1.0)); catch, bad = true; end
    assert(bad, 'ANL: alpha>=1 must error');
    fprintf('  [ok] ANL learning + alpha guard\n');

    % ---- 3. quantile clean split is seed-robust ----
    Xs = rand(200,4); Xs(:,1) = 0.1 + 0.8*(rand(200,1) > 0.5); Ys = double(Xs(:,1) > 0.5) + 1;
    epsilon = 0.7; okRobust = true;
    for sd = 1:4
        os = struct('seed',sd,'learningRate',1e-1,'numEpochs',400,'order',2, ...
                    'sigma',1.0,'pi',1e-2,'classes',[1;2]);
        ms = fitQHOTSKARD(Xs, Ys, 30, os);
        [cl, ~] = splitCleanDifficult(ms, Xs, Ys, epsilon, [1;2]);
        [pr, ~] = predictQHOTSKARD(ms, Xs);
        nCorr = sum(ms.classes(pr) == Ys);
        if abs(numel(cl) - round(epsilon*nCorr)) > 1, okRobust = false; end
    end
    assert(okRobust, 'split: #clean must equal round(epsilon*#correct) for every seed');
    fprintf('  [ok] quantile clean-split (seed robust)\n');

    % ---- 4. full NSARD-TSK stacking + ridge aggregation ----
    opt = struct('seed',0,'learningRate',1e-1,'numEpochs',500,'order',2,'sigma',1.0, ...
                 'pi',1e-3,'epsilon',0.6,'minDifficultRatio',0.2,'maxSub',3, ...
                 'aggBeta',1e-3,'alpha',0.5);
    model = fitStackingQHOTSK(Xs, Ys, 30, opt);
    assert(strcmp(model.baseModels{model.Q}.type,'ANL'), 'stack: last subclassifier is ANL');
    assert(~isempty(model.aggregatorWeights) && ...
           isequal(size(model.aggregatorWeights), [model.Q, 2]), 'stack: aggregator shape');
    [labS, scS] = predictStackingQHOTSK(model, Xs);
    assert(isequal(size(scS),[200,2]) && isequal(size(labS),[200,1]), 'stack: predict shapes');
    fprintf('  [ok] NSARD-TSK stacking + ridge aggregation\n');

    fprintf('ALL TESTS PASSED\n');
end
