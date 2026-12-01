function P = load_initial_params(file, cfg)
    fid = fopen(file, 'r');
    if fid < 0, error('打不开文件: %s', file); end
    fgetl(fid);                                    % 跳过表头（GBK 中文，直接跳过）
    fmt = repmat('%f', 1, 19);
    C = textscan(fid, fmt, 'Delimiter', ',');
    fclose(fid);
    raw = [C{:}];
    if size(raw,1) ~= cfg.n_ch
        error('Q7.csv 通道数 %d 与配置 %d 不符', size(raw,1), cfg.n_ch);
    end
    s = [raw(:,7), raw(:,10), raw(:,13), raw(:,16)];
    k = [raw(:,2), raw(:,3), raw(:,4)];
    s = max(s, 1e-6);            %斜率下限截断，防止 0 或负斜率。
    s = project_slopes(s, cfg);                    % ★ 按凸性开关投影
    k = project_knots(k, cfg);
    P = [zeros(cfg.n_ch,1), s, k];                 % [b=0, s1..s4, k1..k3]
end
