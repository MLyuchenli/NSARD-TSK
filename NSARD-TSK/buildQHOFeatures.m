function Psi = buildQHOFeatures(X, centers, sigma, Drands)
% BUILDQHOFEATURES  QHO-TSK feature matrix Psi(X), i.e. eq. (6) of the paper.
%
%   Psi = [ mu_0(x) ;  x^(1) mu_1(x) ;  x^(1)x^(2) mu_2(x) ;  ... ;
%           (prod_{d=1}^{L} x^(d)) mu_L(x) ]
%
%   X       : N x D inputs.
%   centers : (L+1) x 1 cell. centers{l+1} is the K x D antecedent-centre
%             matrix of the (l+1)-th zero-order TSK fuzzy classifier TSK_{q,l}.
%             Each block has its OWN antecedents -> its own firing vector mu_l
%             (paper: each TSK_{q,l} is an independent zero-order TSK).
%   sigma   : scalar Gaussian width (paper fixes 1.0 for every rule/feature).
%   Drands  : 1 x L indices of the randomly-selected feature subset S_q used
%             for the higher-order products (empty when L = 0).
%
%   Returns Psi : N x (K*(L+1)). Each mu_l block is already normalized within
%   its own K rules (eq. (3)); the full Psi is NOT row-normalized.

    [N, ~] = size(X);
    Lp1    = numel(centers);          % L + 1 blocks
    K      = size(centers{1}, 1);     % rules per zero-order TSK
    Psi    = zeros(N, K * Lp1);

    featProd = ones(N, 1);            % prod_{d=1}^{l} x^(d); = 1 for the l=0 block
    for l = 0:(Lp1 - 1)
        Cl = centers{l + 1};                       % K x D

        % normalized firing strengths mu_l (eqs. (2)-(3)); softmax over rules,
        % computed in log-space with max-subtraction for numerical stability.
        logphi = -0.5 * sqdist(X, Cl) / (sigma^2); % N x K
        logphi = logphi - max(logphi, [], 2);
        ex     = exp(logphi);
        mu     = ex ./ sum(ex, 2);                 % N x K, each row sums to 1

        if l >= 1
            featProd = featProd .* X(:, Drands(l)); % accumulate the feature product
        end

        Psi(:, l*K + (1:K)) = featProd .* mu;       % implicit expansion (N x 1 .* N x K)
    end
end

function d2 = sqdist(X, C)
% Squared Euclidean distances, N x K, between rows of X (N x D) and C (K x D).
    d2 = sum(X.^2, 2) + sum(C.^2, 2).' - 2 * (X * C.');
    d2 = max(d2, 0);   % guard against tiny negative values from round-off
end
