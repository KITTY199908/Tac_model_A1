function [X, y] = load_training_data(file, cfg)
    fid = fopen(file, 'r', 'n', 'UTF-8');
    if fid < 0, error('打不开文件: %s', file); end
    fgetl(fid);                                    % 跳过表头（含 "ADC(r,c)" 引号逗号）
    fmt = ['%f', repmat('%f', 1, cfg.n_ch)];
    C = textscan(fid, fmt, 'Delimiter', ',');
    fclose(fid);
    D = [C{:}];
    y = D(:,1);
    X = D(:,2:end);
    bad = ~isfinite(y) | any(~isfinite(X), 2);
    X = X(~bad,:); y = y(~bad);
end
