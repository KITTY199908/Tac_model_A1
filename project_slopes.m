function s = project_slopes(s, cfg)
% enforce_convex=true 时，强制 s1 ≤ s2 ≤ s3 ≤ s4（每列 ≥ 前一列 + 1e-8），并 s ≤ 10
% enforce_convex=false 时，只保证 s > 1e-6，再 s ≤ 10
% 前向抬升，只抬不降，s1 是锚点。
% [0.5, 0.8, 0.3, 0.9] → [0.5, 0.8, 0.8, 0.9]

    if cfg.enforce_convex
        for j = 2:4
            s(:,j) = max(s(:,j), s(:,j-1) + 1e-8);
        end
    else
        s = max(s, 1e-6);
    end
    s = min(s, 10);
end
