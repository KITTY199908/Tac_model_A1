function w = histogram_weights(y)
    n = numel(y);
    nb = max(5, min(50, round(2*sqrt(n)))); %直方图定分箱数 样本越多，力值分布越细
    [~, edges] = histcounts(y, nb);    %等间距直方图边界
    ids = discretize(y, edges);
    ids = max(1, min(nb, ids));
    cnt = accumarray(ids(:), 1, [nb,1]);
    w = 1 ./ (cnt(ids) + 1);           %样本 权重 
    w = w / max(mean(w), 1e-8);
end
