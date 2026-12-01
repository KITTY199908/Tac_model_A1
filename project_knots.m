function k = project_knots(k, cfg)
% 先 sort(k,2) 排序
% 强制 k1 ≥ 0、k2 ≥ k1+gap、 k2+gap≤k3 ≤ Kmax，再反向夹紧
% gap = 25（ADC 单位），保证拐点不重合

    k = sort(k, 2);
    k(:,1) = max(k(:,1), 0);
    k(:,2) = max(k(:,2), k(:,1) + cfg.gap);
    k(:,3) = max(k(:,3), k(:,2) + cfg.gap);
    k(:,3) = min(k(:,3), cfg.Kmax);
    k(:,2) = min(k(:,2), k(:,3) - cfg.gap);
    k(:,1) = min(k(:,1), k(:,2) - cfg.gap);
    k = max(k, 0);
end
