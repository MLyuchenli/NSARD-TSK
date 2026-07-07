function Yn = injectSymmetricNoise(Y, rate, classes)
% INJECTSYMMETRICNOISE  Symmetric label noise (paper eq. (16)).
% Each label is, with probability `rate`, flipped to one of the other C-1
% classes chosen uniformly at random; otherwise it is kept.
%   Y       : N x 1 integer labels.
%   rate    : flip probability in [0,1).
%   classes : the full list of class labels.
    Y  = Y(:);
    Yn = Y;
    if rate <= 0
        return;
    end
    flipIdx = find(rand(numel(Y), 1) < rate);
    for k = 1:numel(flipIdx)
        i      = flipIdx(k);
        others = classes(classes ~= Y(i));
        Yn(i)  = others(randi(numel(others)));
    end
end
