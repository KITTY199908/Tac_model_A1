function [ei, ej] = build_grid_edges(cfg)
    ei = []; ej = [];
    for r = 1:cfg.rows
        for c = 1:cfg.cols
            id = (r-1)*cfg.cols + c;
            if r < cfg.rows, ei(end+1)=id; ej(end+1)=r*cfg.cols+c; end
            if c < cfg.cols, ei(end+1)=id; ej(end+1)=(r-1)*cfg.cols+c+1; end
        end
    end
    ei = ei(:); ej = ej(:);
end
