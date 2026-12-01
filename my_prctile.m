function p = my_prctile(X, pct, dim)
    if nargin < 3, dim = 1; end
    s = sort(X, dim);
    n = size(X, dim);
    ix = max(1, min(n, round(pct/100*n)));
    if dim == 1
        p = s(ix,:);
    else
        p = s(:,ix);
    end
end
