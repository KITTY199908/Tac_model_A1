function starts = make_start_points(params0, cfg)
    levels = [0.10 100; 0.20 200; 0.30 300; 0.40 400];  % 斜率相对幅度, 拐点绝对幅度(ADC)
    starts = cell(1, cfg.n_starts);
    starts{1} = params0;  % 原始参数保底
    rng(cfg.seed + 1);
    for s = 2:cfg.n_starts
        lvl = levels(min(floor((s-2)/5)+1, 4), :); %s= 1  &&2~6：±10%	±100 ADC  &&7~10：±20%	±200 ADC
        p = params0;
        p(:,2:5) = p(:,2:5) .* (1 + lvl(1)*(2*rand(cfg.n_ch,4)-1)); % 斜率扰动0.9-1.1； 
        p(:,6:8) = p(:,6:8) + lvl(2)*(2*rand(cfg.n_ch,3)-1);        % 拐点扰动-100~100；
        p(:,2:5) = project_slopes(max(p(:,2:5), 1e-6), cfg);        % 斜率扰动限制 凸形
        p(:,6:8) = project_knots(p(:,6:8), cfg);
        starts{s} = p;
    end
end
