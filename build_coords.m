function coords = build_coords(cfg)
%BUILD_COORDS 生成 192×2 归一化坐标表 [行/15, 列/11]，坐标范围 0~1。
%
% ★ 必须按行优先排列：训练数据列顺序是 ADC(0,0), ADC(0,1)...ADC(0,11),
%   ADC(1,0)...，即通道 k 对应电极 (r=floor(k/cols), c=mod(k,cols))。
%   原来的 rr(:)/cc(:) 是列优先展开，和 F*coords 的按列对应会错位。
%   这里改用 repelem/repmat 显式生成行优先序列，与 Python 版一致。

    rows_vec = repelem((0:cfg.rows-1)', cfg.cols);   % 每个行号重复 cols 次
    cols_vec = repmat((0:cfg.cols-1)', cfg.rows, 1); % 列号序列重复 rows 次
    coords = [rows_vec/(cfg.rows-1), cols_vec/(cfg.cols-1)];
end
