function plot_figures(which)
    % Draw the figures of the paper from output/plot_data.mat.
    %
    %   plot_figures               all figures
    %   plot_figures('main')       Figures 1-9
    %   plot_figures('regional')   Figures 6-9
    %   plot_figures('controls')   Figure S9
    %
    % Figures 1 and 2 are finished artwork and are copied from input/assets.
    % Run "python src/plot_figures.py --prepare-only" first when plot_data.mat is missing.
    if nargin < 1
        which = 'all';
    end
    which = validatestring(which, {'all', 'main', 'regional', 'controls'});
    root = fileparts(fileparts(mfilename('fullpath')));
    D = load(fullfile(root, 'output', 'plot_data.mat'));
    out = fullfile(root, 'figure');
    if ~exist(out, 'dir')
        mkdir(out);
    end

    % One font for all figures.
    font = 'Arial';
    assert(any(strcmp(listfonts, font)), 'Font %s is not installed.', font);
    settings = {'defaultAxesFontName', 'defaultTextFontName', 'defaultAxesFontSize', ...
        'defaultAxesLineWidth', 'defaultAxesTickDir'};
    previous = get(groot, settings);
    restore = onCleanup(@() set(groot, settings, previous));
    set(groot, settings, {font, font, 11, 1, 'out'});

    if ismember(which, {'all', 'main'})
        copyfile(fullfile(root, 'input', 'assets', 'Figure_*'), out);
        figure_3(D, out);
        figure_4(D, out);
        figure_5(D, out);
    end
    if ismember(which, {'all', 'main', 'regional'})
        S = figure_style(root);
        figure_6(D, S, out);
        figure_7(D, S, out);
        figure_8(D, S, out);
        figure_9(D, S, out);
    end
    if strcmp(which, 'all')
        figure_S1(D, out);
        figure_S2(D, out);
        figure_S3(D, out);
        figure_S4(D, out);
        figure_S5(D, out);
        figure_S6(D, out);
        figure_S7(D, out);
        figure_S8(D, out);
    end
    if ismember(which, {'all', 'controls'})
        figure_S9(D, out);
    end
end

function figure_3(D, out)
    % Training size and accuracy of the universal model and S_C.
    P = palette();
    f = canvas(7.2, 3.0);
    for k = 1:2
        ax = axes(f, 'Position', [.09+(k-1)*.49 .20 .36 .70]);
        hold(ax, 'on');
        if k == 1
            a = D.universal_train;
            b = D.universal_test;
            name = 'Universal model';
        else
            a = D.compact_train;
            b = D.compact_test;
            name = 'S_C';
        end
        semilogx(ax, D.size_n, a, '-o', 'Color', P.teal, 'MarkerFaceColor', P.teal, 'LineWidth', ...
            1.5, 'MarkerSize', 5);
        semilogx(ax, D.size_n, b, '--s', 'Color', P.rust, 'MarkerFaceColor', 'w', 'LineWidth', ...
            1.5, 'MarkerSize', 5);
        set(ax, 'XScale', 'log', 'XTick', [1 10 100 2000], 'XTickLabel', {'1', '10', '100', ...
            '2,000'}, 'XLim', [.8 2800]);
        if k == 1
            ylim(ax, [.5 1.03]);
        else
            ylim(ax, [-.5 1.03]);
        end
        xlabel(ax, 'Training size');
        ylabel(ax, 'NSE [-]');
        panel(ax, char(96+k), name);
        legend(ax, {'In-sample', 'Out-of-sample'}, 'Location', 'southeast', 'Box', 'off', ...
            'FontSize', 9);
        if k == 2
            text(ax, 1, .92, 'Undefined at 1', 'Color', P.teal, 'FontSize', 8, ...
                'VerticalAlignment', 'top');
        end
    end
    save_figure(f, out, 'Figure_3');
end

function figure_4(D, out)
    % Surrogate NSE against VIC NSE for sampled parameter vectors.
    P = palette();
    f = canvas(8.6, 6.4);
    for row = 1:2
        for k = 1:3
            ax = axes(f, 'Position', [.075+(k-1)*.32 .61-(row-1)*.49 .20 .31]);
            if row == 1
                t = 'training';
                word = 'in-sample';
            else
                t = 'development';
                word = 'out-of-sample';
            end
            xy = D.(sprintf('fid_%s_%d', t, k));
            hex_density(ax, xy(:, 1), xy(:, 2));
            xlabel(ax, 'NSE_{VIC} [-]');
            ylabel(ax, ['NSE_{' P.surrogates{k} '} [-]']);
            title(ax, [char(96+(row-1)*3+k) '  ' P.surrogates{k} ' ' word], 'FontSize', 10.5, ...
                'FontWeight', 'bold', 'HorizontalAlignment', 'left');
            ax.TitleHorizontalAlignment = 'left';
            set(ax, 'FontSize', 9, 'TickDir', 'in', 'LineWidth', .9, ...
                'XTick', [-30 -20 -10 0], 'YTick', [-30 -20 -10 0]);
            ax.XLabel.FontSize = 10;
            ax.YLabel.FontSize = 10;
            text(ax, .04, .94, sprintf('R^2 = %.4f', D.fidelity_r2(row, k)), 'Units', ...
                'normalized', 'VerticalAlignment', 'top', 'FontSize', 9, ...
                'BackgroundColor', 'w', 'Margin', 1);
        end
    end
    save_figure(f, out, 'Figure_4');
end

function figure_5(D, out)
    % Transfer of the optimized parameters to VIC (a-c) and effect of the refinement (d-f).
    P = palette();
    f = canvas(8.6, 5.3);
    left = [.064 .390 .716];
    width = .208;
    height = .36;
    dark = [.74 .43 .35; .31 .49 .55; .44 .55 .37];
    light = [.92 .82 .79; .78 .84 .85; .82 .85 .80];
    limits = {[-36 2.2], [-142 6], [-62 3]};
    step = [5 20 10];
    note = [.035 .965; .33 .21; .035 .965];
    names = {'S_C', 'S_{ref}', 'S_{ref-full}'};
    for k = 1:3
        ax = axes(f, 'Position', [left(k) .595 width height]);
        xy = D.(sprintf('transfer_%d', k));
        hex_bins(ax, xy(:, 1), xy(:, 2), [min(xy); max(xy)], 40);
        hold(ax, 'on');
        t = linspace(limits{k}(1), limits{k}(2), 136);
        t(4:4:end) = NaN;
        plot(ax, t, t, '-', 'Color', [.2 .2 .2], 'LineWidth', 1);
        ticks = -200:step(k):0;
        set(ax, 'XLim', limits{k}, 'YLim', limits{k}, 'XTick', ticks, 'YTick', ticks, ...
            'ColorScale', 'log');
        colormap(ax, interp1([0 1], [light(k, :); dark(k, :)], linspace(0, 1, 256)));
        text(ax, note(k, 1), note(k, 2), {sprintf('{\\itR}^2 = %.3f', D.transfer_r2(k)), ...
            sprintf('median |\\DeltaNSE| = %.3f', D.transfer_gap(k))}, 'Units', ...
            'normalized', 'VerticalAlignment', 'top', 'FontSize', 7.5);
        xlabel(ax, ['NSE_{' names{k} '} [-]']);
        ylabel(ax, 'NSE_{VIC} [-]');
        p = ax.Position;
        cb = colorbar(ax);
        ax.Position = p;
        cb.Position = [p(1)+p(3)+.006 p(2) .009 p(4)];
        cb.FontSize = 7;
        cb.Label.String = 'Point density';
        cb.Label.FontSize = 8;
        framed_panel(ax, char(96+k));
    end

    % Gap after each refinement round, and the surrogates without refinement.
    ax = axes(f, 'Position', [left(1) .095 width height]);
    hold(ax, 'on');
    colors = [.61 .48 .31; .54 .44 .57; P.surrogate_colors(3, :)];
    labels = {'S_C control', 'Shared control', 'S_{ref-full}'};
    markers = 'sd^';
    lines = gobjects(1, 4);
    lines(1) = plot(ax, 0:3, D.history_gap, '-o', 'Color', dark(1, :), 'LineWidth', 1.4, ...
        'MarkerSize', 5, 'MarkerFaceColor', dark(1, :), 'DisplayName', 'S_C');
    for k = 1:3
        lines(k+1) = plot(ax, (k-2)*.16, D.unrefined_gap(k), markers(k), 'Color', ...
            colors(k, :), 'MarkerFaceColor', colors(k, :), 'MarkerSize', 5, ...
            'DisplayName', labels{k});
    end
    x = [-.52 1.12 2.12 3.12];
    y = D.history_gap(:)'.*[.66 1.25 1.25 1.25];
    for k = 1:4
        text(ax, x(k), y(k), sprintf('%.3f', D.history_gap(k)), ...
            'FontSize', 7.5, 'Color', dark(1, :));
    end
    set(ax, 'YScale', 'log', 'XLim', [-.6 3.8], 'YLim', [.005 1.5], 'XTick', 0:3);
    xlabel(ax, 'Refinement round');
    ylabel(ax, 'Median |\DeltaNSE| [-]');
    lg = legend(ax, lines, 'Location', 'northeast', 'Box', 'off', 'FontSize', 7);
    lg.ItemTokenSize = [14 9];
    framed_panel(ax, 'd');

    % Errors of refined and unrefined surrogates at the same regional parameters.
    ax = axes(f, 'Position', [left(2) .095 width height]);
    hold(ax, 'on');
    colors = [dark(1, :); .86 .66 .55; .54 .44 .57; P.surrogate_colors(3, :)];
    labels = {'S_C, refined', 'S_C, not refined', 'Shared control', 'S_{ref-full}'};
    for k = 1:4
        v = sort(max(D.refinement_error(:, k), 1e-4));
        plot(ax, v, (1:numel(v))'/numel(v), 'Color', colors(k, :), 'LineWidth', 1.4, ...
            'DisplayName', labels{k});
    end
    set(ax, 'XScale', 'log', 'XLim', [1e-4 2e3], 'XTick', 10.^(-4:2:2), 'YLim', [0 1], ...
        'YTick', 0:.2:1);
    xlabel(ax, '|\DeltaNSE| at the same parameters [-]');
    ylabel(ax, 'Empirical CDF [-]');
    lg = legend(ax, 'Location', 'southeast', 'Box', 'off', 'FontSize', 7);
    lg.ItemTokenSize = [10 9];
    framed_panel(ax, 'e');

    % Gap against the distance to the nearest refinement run.
    ax = axes(f, 'Position', [left(3) .095 width height]);
    hold(ax, 'on');
    colors = [dark(1, :); P.method_colors([3 4 2 1], :)];
    colors(2, :) = [.88 .62 .30];
    labels = {'Regional S_C', 'dPL^g', 'dPL^{ug}', 'dPL^{local}', 'SCE-UA'};
    lines = gobjects(1, 6);
    all = zeros(0, 2);
    shade = zeros(0, 3);
    for k = 1:5
        v = D.(sprintf('refinement_distance_%d', k));
        all = [all; v]; %#ok<AGROW>
        shade = [shade; repmat(colors(k, :), size(v, 1), 1)]; %#ok<AGROW>
        lines(k) = plot(ax, NaN, NaN, 'o', 'MarkerSize', 4, 'Color', colors(k, :), ...
            'MarkerFaceColor', colors(k, :), 'DisplayName', labels{k});
    end
    order = randperm(RandStream('twister', 'Seed', 1), size(all, 1));
    scatter(ax, max(all(order, 1), 1e-3), max(all(order, 2), 1e-4), 3, shade(order, :), ...
        'filled', 'MarkerFaceAlpha', .22);
    edges = [0 .003 .01 .03 .1 .2 .3 .5 1 2];
    x = nan(1, numel(edges)-1);
    y = x;
    for k = 1:numel(x)
        use = all(:, 1) > edges(k)&all(:, 1) <= edges(k+1);
        x(k) = median(max(all(use, 1), 1e-3));
        y(k) = median(all(use, 2));
    end
    lines(6) = plot(ax, x, y, 'k-', 'LineWidth', 1.6, 'DisplayName', 'Median');
    set(ax, 'XScale', 'log', 'YScale', 'log', 'XLim', [1e-3 2.2], 'YLim', [1e-4 500], ...
        'XTick', 10.^(-3:0), 'YTick', 10.^(-4:2:2));
    xlabel(ax, 'Distance to refinement runs [-]');
    ylabel(ax, '|\DeltaNSE| [-]');
    lg = legend(ax, lines, 'Location', 'northwest', 'Box', 'off', 'FontSize', 7, ...
        'NumColumns', 2);
    lg.ItemTokenSize = [10 9];
    framed_panel(ax, 'f');
    save_figure(f, out, 'Figure_5');
end

function framed_panel(ax, letter)
    % Axis style of Figure 5.
    set(ax, 'FontSize', 8, 'TickDir', 'in', 'LineWidth', .9, 'Box', 'on', ...
        'Layer', 'top', 'XTickLabelRotation', 0);
    set([ax.XLabel ax.YLabel], 'FontSize', 9);
    t = title(ax, letter, 'FontSize', 10.5, 'FontWeight', 'bold');
    ax.TitleHorizontalAlignment = 'left';
    set(t, 'Units', 'normalized');
    t.Position(2) = 1.02;
end

function figure_6(D, S, out)
    % Per-cell dPL and SCE-UA scores. Values below -2 are drawn at -2.
    f = styled_canvas(S.Figure6);
    ax = styled_axes(f, S.Figure6.positions(1, :), 9, 'Figure6a');
    hold(ax, 'on');
    x = D.illustrated_nse_1(:);
    y = D.illustrated_nse_2(:);
    styled_cdf(ax, max(x, -2), S.colors.SCE, 1.9, sprintf('SCE-UA (median = %.3f)', median(x)));
    styled_cdf(ax, max(y, -2), S.colors.local, 1.9, sprintf('dPL^{local} (median = %.3f)', median(y)));
    set(ax, 'XLim', [-2 1], 'YLim', [0 1], 'XTick', [-2 -1 0 .5 1], 'YTick', 0:.2:1, ...
        'TickLength', [.012 .012]);
    set(ax, 'XTickLabel', {'-2.0', '-1.0', '0.0', '0.5', '1.0'}, 'YTickLabel', ...
        compose('%.1f', 0:.2:1));
    xlabel(ax, S.figure6_labels{1}, 'FontSize', 10);
    ylabel(ax, S.figure6_labels{2}, 'FontSize', 10);
    title(ax, 'a', 'FontSize', 10, 'FontWeight', 'bold', 'HorizontalAlignment', 'left');
    ax.TitleHorizontalAlignment = 'left';
    legend(ax, 'Location', 'northwest', 'Box', 'off', 'FontSize', 8);
    ax = styled_axes(f, S.Figure6.positions(2, :), 9, 'Figure6b');
    hold(ax, 'on');
    scatter(ax, max(x, -2), max(y, -2), 13, S.colors.local, 'filled', 'MarkerFaceAlpha', .43, ...
        'MarkerEdgeColor', 'none');
    plot(ax, [-2 1], [-2 1], 'k-', 'LineWidth', 1.15);
    set(ax, 'XLim', [-2 1], 'YLim', [-2 1], 'XTick', -2:1, 'YTick', -2:1, 'TickLength', ...
        [.012 .012]);
    xlabel(ax, S.figure6_labels{3}, 'FontSize', 10);
    ylabel(ax, S.figure6_labels{4}, 'FontSize', 10);
    title(ax, 'b', 'FontSize', 10, 'FontWeight', 'bold', 'HorizontalAlignment', 'left');
    ax.TitleHorizontalAlignment = 'left';
    text(ax, .04, .95, 'n = 1,131', 'Units', 'normalized', 'VerticalAlignment', 'top', ...
        'FontSize', 8);
    f.UserData = struct('raw_x', x, 'raw_y', y, 'display_floor', -2, 'seed', 0);
    styled_export(f, out, 'Figure_6', 'png');
end

function figure_7(D, S, out)
    % Estimates at monitored and withheld cells. All maps use one mapper seed.
    local = D.illustrated_nse_2(:);
    g = D.illustrated_nse_3(:);
    ug = D.illustrated_nse_4(:);
    f = styled_canvas(S.Figure7);
    dc = color_scale(S.delta_anchors, 256);
    sc = color_scale(S.sequential_anchors, 256);
    sc8 = sc(floor(linspace(1, 256, 8)), :);
    ax = styled_axes(f, S.Figure7.positions(1, :), 9, 'Figure7a');
    styled_map(ax, D, local-g, [-2 2], dc, S);
    styled_colorbar(ax, [-2 2], dc, [-2 0 2], S.figure7_labels{6}, true, S);
    ins = inset_axes(ax, S.inset_scatter, 'Figure7a_scatter', S);
    styled_scatter(ins, g, local, S.colors.local, S.figure7_labels{1}, S.figure7_labels{2}, [-2 1], ...
        [-2 -1 0 1], .45);
    panel_letter(f, ax, 'a', '', S);
    ax = styled_axes(f, S.Figure7.positions(2, :), 9, 'Figure7b');
    styled_map(ax, D, g-ug, [-2 2], dc, S);
    styled_colorbar(ax, [-2 2], dc, [-2 0 2], S.figure7_labels{6}, true, S);
    ins = inset_axes(ax, S.inset_scatter, 'Figure7b_scatter', S);
    styled_scatter(ins, g, ug, S.colors.ug, S.figure7_labels{1}, S.figure7_labels{3}, [-2 1], ...
        [-2 -1 0 1], .45);
    panel_letter(f, ax, 'b', '', S);
    ax = styled_axes(f, S.Figure7.positions(3, :), 9, 'Figure7c');
    styled_map(ax, D, D.illustrated_rank_4(:), [0 100], sc8, S);
    styled_colorbar(ax, [0 100], sc8, [0 25 50 75 100], S.figure7_labels{4}, false, S);
    ins = inset_axes(ax, S.inset_cdf_pdf, 'Figure7c_cdf', S);
    hold(ins, 'on');
    styled_cdf(ins, D.illustrated_rank_3(:), S.colors.g, 1.25, 'dPL^g');
    styled_cdf(ins, D.illustrated_rank_4(:), S.colors.ug, 1.25, 'dPL^{ug}');
    styled_cdf(ins, D.illustrated_rank_5(:), S.colors.SCE, 1.25, sprintf('nearest-neighbor\nSCE-UA'));
    set(ins, 'XLim', [0 100], 'YLim', [0 1], 'XTick', [0 30 60 90], 'YTick', ...
        [0 .25 .5 .75 1], 'YTickLabel', {'0.00', '0.25', '0.50', '0.75', '1.00'});
    xlabel(ins, S.figure7_labels{4}, 'FontSize', 6.8);
    ylabel(ins, S.figure7_labels{5}, 'FontSize', 6.8);
    lg = legend(ins, {'dPL^g', 'dPL^{ug}', sprintf('nearest-neighbor\nSCE-UA')}, 'Location', ...
        'northwest', 'Box', 'off', 'FontSize', 5.6);
    if isprop(lg, 'ItemTokenSize')
        lg.ItemTokenSize = [12 6];
    end
    panel_letter(f, ax, 'c', '', S);
    f.UserData = struct('seed', S.illustrated_seed, 'cell_id', D.cell_id, 'g', g, 'ug', ug, ...
        'local', local);
    styled_export(f, out, 'Figure_7', 'png');
end

function figure_8(D, S, out)
    % Maps and density of expt.
    f = styled_canvas(S.Figure8);
    sc = color_scale(S.sequential_anchors, 256);
    sc8 = sc(floor(linspace(1, 256, 8)), :);
    names = {'SCE-UA', 'dPL^g', 'dPL^{ug}'};
    ex = [D.illustrated_parameters_1(:, 5), D.illustrated_parameters_3(:, 5), ...
        D.illustrated_parameters_4(:, 5)];
    colors = [S.colors.SCE; S.colors.g; S.colors.ug];
    % Include a dense grid near the upper bound so narrow peaks are not bridged.
    support = unique([linspace(3, 30, 600), 30-logspace(-8, log10(.5), 1200)]);
    pdf_values = zeros(numel(support), 3);
    for k = 1:3
        ax = styled_axes(f, S.Figure8.positions(k, :), 9, sprintf('Figure8%c', 96+k));
        styled_map(ax, D, ex(:, k), [3 30], sc8, S);
        styled_colorbar(ax, [3 30], sc8, [3 6 11 16 21 26 30], S.figure8_labels{1}, false, S);
        panel_letter(f, ax, char(96+k), names{k}, S);
        if k == 2
            ins = inset_axes(ax, S.inset_cdf_pdf, 'Figure8b_pdf', S);
            hold(ins, 'on');
            for j = 1:3
                bandwidth = .18*std(ex(:, j), 0);
                assert(bandwidth>0);
                density = mean(exp(-.5*((support(:)-ex(:, j)')./bandwidth).^2), 2) ...
                    /(bandwidth*sqrt(2*pi));
                pdf_values(:, j) = density;
                plot(ins, support, density, 'Color', colors(j, :), 'LineWidth', 1.25, ...
                    'DisplayName', names{j});
            end
            set(ins, 'XLim', [3 30], 'YLim', S.pdf_ylim, 'XTick', [10 20 30], 'YTick', ...
                0:.02:.08, 'YTickLabel', compose('%.2f', 0:.02:.08));
            xlabel(ins, S.figure8_labels{1}, 'FontSize', 6.8);
            ylabel(ins, S.figure8_labels{2}, 'FontSize', 6.8);
            lg = legend(ins, names, 'Location', 'northwest', 'Box', 'off', 'FontSize', 5.8);
            if isprop(lg, 'ItemTokenSize')
                lg.ItemTokenSize = [12 6];
            end
        end
    end
    f.UserData = struct('seed', S.illustrated_seed, 'expt', ex, 'support', support, ...
        'density', pdf_values, 'pdf_ylim', S.pdf_ylim);
    styled_export(f, out, 'Figure_8', 'png');
end

function figure_9(D, S, out)
    % Sampled and estimated parameters at the two example cells.
    f = styled_canvas(S.Figure9);
    ranges = [0 1; 0 50; 0 1; .2 1; 3 30; S.figure9_nse_limits'];
    checks = struct('seed', S.illustrated_seed, 'point_ids', D.point_ids, 'ranges', ranges, ...
        'point_values', zeros(3, 6, 2));
    for k = 1:2
        ax = styled_axes(f, S.Figure9.positions(k, :), 10, sprintf('Figure9%c', 96+k));
        hold(ax, 'on');
        ind = find(D.cell_id(:) == D.point_ids(k));
        assert(isscalar(ind));
        raw = [D.prior_parameters, D.prior_nse(:, ind)];
        yy = (raw-ranges(:, 1)')./diff(ranges, 1, 2)';
        patch(ax, repmat([1:6 nan]', 1, size(raw, 1)), [yy, nan(size(yy, 1), 1)]', 'w', ...
            'FaceColor', 'none', 'EdgeColor', [.65 .65 .65], 'EdgeAlpha', .18, 'LineWidth', ...
            .3, 'Tag', 'Ensemble2200');
        methods = [3 4 1];
        handles = gobjects(1, 3);
        for j = 1:3
            par = D.(sprintf('illustrated_parameters_%d', methods(j)));
            nse = D.(sprintf('illustrated_nse_%d', methods(j)));
            values = [par(ind, :), nse(ind)];
            checks.point_values(j, :, k) = values;
            normvalues = (values-ranges(:, 1)')./diff(ranges, 1, 2)';
            width = 2;
            if j == 3
                width = .9;
            end
            handles(j) = plot(ax, 1:6, normvalues, 'Color', S.colors9(j, :), 'LineWidth', ...
                width, 'Tag', sprintf('Method%d', j));
        end
        set(ax, 'XLim', [.98 6.02], 'YLim', [0 1], 'Visible', 'off');
        ticks = {{.2, .4, .6, .8}, {10, 20, 30, 40, 50}, {.2, .4, .6, .8}, {.2, .4, .6, .8}, ...
            {5, 10, 15, 20, 25, 30}, {-50, -40, -30, -20, -10, 1}};
        for j = 1:6
            plot(ax, [j j], [0 1], 'k-', 'LineWidth', .75, 'Clipping', 'off');
            tv = cell2mat(ticks{j});
            ty = (tv-ranges(j, 1))/diff(ranges(j, :));
            for q = 1:numel(tv)
                plot(ax, [j j+.018], [ty(q) ty(q)], 'k-', 'LineWidth', .5);
                text(ax, j-.035, ty(q), sprintf('%g', tv(q)), ...
                    'FontSize', 10, 'HorizontalAlignment', 'right', 'VerticalAlignment', ...
                    'middle', 'Clipping', 'off');
            end
            text(ax, j, -.015, S.figure9_labels{j}, 'Rotation', 90, ...
                'FontSize', 10, 'HorizontalAlignment', 'right', 'VerticalAlignment', ...
                'middle', 'Clipping', 'off');
        end
        text(ax, 1, 1.025, sprintf('%c Point %d', 96+k, k), 'FontSize', 13, 'FontWeight', ...
            'bold', 'VerticalAlignment', 'bottom', 'Clipping', 'off');
        if k == 1
            lg = legend(ax, handles, {'dPL^g', 'dPL^{ug}', 'SCE-UA'}, 'Orientation', ...
                'horizontal', 'Box', 'off', 'FontSize', 10, 'Units', ...
                'normalized');
            lg.Position = [.61 .968 .38 .025];
        end
    end
    assert(all(checks.point_values(:, 6, :) >= ranges(6, 1), 'all'));
    % Retain the vertical labels with a small clear margin at the export edge.
    drawnow;
    t = findall(f, 'Type', 'text', 'Rotation', 90);
    for k = 1:numel(t)
        ax = ancestor(t(k), 'axes');
        bottom = ax.Position(2)+t(k).Extent(2)*ax.Position(4);
        if bottom<.003
            q = t(k).Position;
            q(2) = q(2)+(.003-bottom)/ax.Position(4);
            t(k).Position = q;
        end
    end
    f.UserData = checks;
    styled_export(f, out, 'Figure_9', 'jpg');
end

function figure_S1(D, out)
    % Surrogate errors near the best sampled vectors.
    P = palette();
    f = canvas(7.2, 2.8);
    for k = 1:3
        ax = axes(f, 'Position', [.08+(k-1)*.325 .23 .225 .65]);
        hold(ax, 'on');
        for j = 1:3
            v = D.(sprintf('near_%d', j));
            plot_cdf(ax, v(:, k), P.surrogate_colors(j, :), P.surrogates{j}, k ~= 2);
        end
        if k ~= 2
            signed_ticks(ax, 'x');
        else
            xlim(ax, [-1 1]);
        end
        names = {'Absolute NSE error', 'Rank correlation', 'Signed NSE error'};
        xlabel(ax, names{k});
        ax.XLabel.FontSize = 10;
        if k == 1
            ylabel(ax, 'Empirical CDF [-]');
            legend(ax, 'Location', 'southeast', 'Box', 'off', 'FontSize', 7);
        end
        panel(ax, char(96+k), '');
    end
    save_figure(f, out, 'Figure_S1');
end

function figure_S2(D, out)
    % Mean NDVI and LAI in the calibration period.
    f = canvas(7.2, 4.2);
    for k = 1:2
        ax = axes(f, 'Position', [.04+(k-1)*.49 .06 .44 .87]);
        if k == 1
            v = D.NDVI;
            lim = [-.2 1];
            name = 'NDVI';
        else
            v = D.LAI;
            lim = [0 10];
            name = 'LAI';
        end
        cell_map(ax, D, v, lim, land_colors(), [name ' [-]']);
        panel(ax, char(96+k), name);
    end
    save_figure(f, out, 'Figure_S2');
end

function figure_S3(D, out)
    % Moran's I of the estimated parameters.
    P = palette();
    f = canvas(7.2, 3);
    ax = axes(f, 'Position', [.09 .20 .87 .70]);
    mapped = [1 3 4];
    b = bar(ax, D.moran, 'grouped');
    for k = 1:3
        b(k).FaceColor = P.method_colors(mapped(k), :);
    end
    set(ax, 'XTickLabel', {'infilt', 'Dsmax', 'Ds', 'Ws', 'expt'});
    ylabel(ax, 'Moran''s I [-]');
    legend(ax, P.methods(mapped), 'Location', 'northoutside', 'Orientation', 'horizontal', ...
        'Box', 'off');
    box(ax, 'on');
    save_figure(f, out, 'Figure_S3');
end

function figure_S4(D, out)
    % Transfer gaps and direct VIC skill of the three surrogates.
    P = palette();
    f = canvas(7.2, 5.0);
    names = {'Absolute NSE gap', 'Absolute B(NSE) gap', 'Calibration NSE [-]', ...
        '2020–2021 NSE [-]'};
    for k = 1:4
        ax = axes(f, 'Position', [.10+mod(k-1, 2)*.49 .59-floor((k-1)/2)*.47 .36 .32]);
        hold(ax, 'on');
        for j = 1:3
            if k == 1
                v = D.(sprintf('primary_gap_%d', j));
            elseif k == 2
                v = D.(sprintf('primary_bounded_%d', j));
            elseif k == 3
                v = D.(sprintf('primary_%d_calibration', j));
            else
                v = D.(sprintf('primary_%d_validation', j));
            end
            plot_cdf(ax, v, P.surrogate_colors(j, :), P.surrogates{j}, k ~= 2);
        end
        if k ~= 2
            signed_ticks(ax, 'x');
        end
        xlabel(ax, names{k});
        ylabel(ax, 'Empirical CDF [-]');
        panel(ax, char(96+k), '');
        if k == 1
            legend(ax, 'Location', 'southeast', 'Box', 'off', 'FontSize', 8);
        end
    end
    save_figure(f, out, 'Figure_S4');
end

function figure_S5(D, out)
    % Search regions of the regional and local estimates.
    P = palette();
    f = canvas(7.2, 5.0);
    reglabels = {'Regional S_C', 'dPL^{local}', 'SCE-UA'};
    rc = [P.surrogate_colors(1, :); P.method_colors(2, :); P.method_colors(1, :)];
    for k = 1:6
        ax = axes(f, 'Position', [.08+mod(k-1, 3)*.325 .59-floor((k-1)/3)*.47 .225 .32]);
        hold(ax, 'on');
        if k <= 3
            for j = 1:3
                v = D.(sprintf('region_%d', j));
                plot_cdf(ax, v(:, k), rc(j, :), reglabels{j}, false);
            end
            names = {'Normalized distance', 'expt [-]', 'Dsmax [mm/day]'};
            xlabel(ax, names{k});
            ax.XLabel.FontSize = 10;
            if k == 1
                ylabel(ax, 'Empirical CDF [-]');
                legend(ax, 'Location', 'southeast', 'Box', 'off', 'FontSize', 6);
            end
        else
            v = D.(sprintf('region_%d', k-3));
            scatter(ax, v(:, 1), signed_log(v(:, 4)), 3, rc(k-3, :), 'filled', 'MarkerFaceAlpha', .25);
            signed_ticks(ax, 'y');
            xlabel(ax, 'Normalized distance');
            ylabel(ax, 'Absolute NSE gap');
        end
        panel(ax, char(96+k), '');
        set(ax, 'FontSize', 8);
        ax.XLabel.FontSize = 9;
        ax.YLabel.FontSize = 9;
        if k>4
            ylabel(ax, '');
        end
    end
    save_figure(f, out, 'Figure_S5');
end

function figure_S6(D, out)
    % Median transfer gap after each refinement round.
    P = palette();
    f = canvas(7.2, 3.0);
    ax = axes(f, 'Position', [.12 .20 .82 .70]);
    hold(ax, 'on');
    plot(ax, 0:3, D.history_gap, '-o', 'Color', P.surrogate_colors(1, :), 'LineWidth', 1.5, ...
        'MarkerFaceColor', P.surrogate_colors(1, :));
    set(ax, 'YScale', 'log', 'XTick', 0:3, 'XTickLabel', {'0', '1', '2', '3'});
    yline(ax, .05, '--', 'Minimum gap criterion', 'FontSize', 8);
    yline(ax, .01, ':', 'Strict gap criterion', 'FontSize', 8, 'LabelHorizontalAlignment', 'left');
    ylim(ax, [.007 .7]);
    xlabel(ax, 'Refinement round');
    ylabel(ax, 'Median absolute NSE gap');
    box(ax, 'on');
    save_figure(f, out, 'Figure_S6');
end

function figure_S7(D, out)
    % All withheld blocks, and training, buffer and withheld cells of two folds.
    P = palette();
    f = canvas(7.2, 3.1);
    fold = [1 5];
    region_colors = [P.method_colors(1, :); .86 .86 .86; P.method_colors(3, :)];
    ax = axes(f, 'Position', [.02 .04 .30 .90]);
    number = unique(D.folds(:))';
    block_colors = [P.method_colors; .55*P.method_colors+.45];
    cell_map(ax, D, D.folds, number([1 end])+[-.5 .5], block_colors, '');
    delete(findobj(f, 'Type', 'ColorBar'));
    for k = number
        use = D.folds == k;
        text(ax, median(D.lon(use)), median(D.lat(use)), sprintf('%d', k), 'FontSize', 9, ...
            'FontWeight', 'bold', 'HorizontalAlignment', 'center');
    end
    panel(ax, 'a', 'Withheld blocks');
    for k = 1:2
        ax = axes(f, 'Position', [.35+(k-1)*.33 .04 .30 .90]);
        cell_map(ax, D, D.(sprintf('mask_%d', fold(k))), [0 2], region_colors, ...
            '0 train, 1 buffer, 2 test');
        panel(ax, char(97+k), sprintf('Fold %d', fold(k)));
    end
    save_figure(f, out, 'Figure_S7');
end

function figure_S8(D, out)
    % Direct VIC skill in the calibration and validation periods.
    P = palette();
    f = canvas(7.2, 3.1);
    for k = 1:2
        ax = axes(f, 'Position', [.10+(k-1)*.49 .21 .36 .69]);
        hold(ax, 'on');
        if k == 1
            t = 'calibration';
            name = 'Calibration';
        else
            t = 'validation';
            name = '2020–2021';
        end
        for j = 1:5
            plot_cdf(ax, D.(sprintf('skill_%d_%s', j, t)), P.method_colors(j, :), P.methods{j}, true);
        end
        signed_ticks(ax, 'x');
        xlabel(ax, 'VIC NSE [-]');
        ylabel(ax, 'Empirical CDF [-]');
        panel(ax, char(96+k), name);
        if k == 1
            legend(ax, 'Location', 'northwest', 'Box', 'off', 'FontSize', 7);
        end
    end
    save_figure(f, out, 'Figure_S8');
end

function figure_S9(D, out)
    % Independent test, capacity control and local controls.
    colors = [.74 .42 .35; .31 .49 .57; .44 .51 .44; .61 .48 .31; .54 .44 .57];
    names = {'S_C, refined', 'S_{ref}', 'S_{ref-full}', 'S_C control', 'Shared control'};
    f = canvas(7.2, 5.0);
    for k = 1:4
        ax = axes(f, 'Position', [.12+mod(k-1, 2)*.47 .59-floor((k-1)/2)*.46 .35 .31], ...
            'Tag', sprintf('FigureS9%c', 96+k));
        hold(ax, 'on');
        if k == 1
            for j = 1:5
                plot_cdf(ax, D.extra_test_mae(:, j), colors(j, :), names{j}, true);
            end
            signed_ticks(ax, 'x');
            xlabel(ax, 'Mean absolute NSE error [-]');
            ylabel(ax, 'Empirical CDF [-]');
            legend(ax, 'Location', 'southeast', 'Box', 'off', 'FontSize', 7);
        elseif k == 2
            for j = 1:2
                plot_cdf(ax, D.extra_capacity_gap(:, j), colors(j+3, :), names{j+3}, true);
            end
            xlim(ax, [0 6]);
            signed_ticks(ax, 'x');
            xlabel(ax, 'Absolute NSE gap [-]');
            ylabel(ax, 'Empirical CDF [-]');
            legend(ax, 'Location', 'southeast', 'Box', 'off', 'FontSize', 7);
        elseif k == 3
            plot_cdf(ax, D.extra_local_gap(:, 1), colors(4, :), 'S_C local', true);
            plot_cdf(ax, D.extra_local_gap(:, 2), colors(3, :), 'S_{ref-full} local', true);
            signed_ticks(ax, 'x');
            xlabel(ax, 'Absolute NSE gap [-]');
            ylabel(ax, 'Empirical CDF [-]');
            legend(ax, 'Location', 'southeast', 'Box', 'off', 'FontSize', 7);
        else
            values = D.extra_reduced_pair;
            v = signed_log(values);
            scatter(ax, v(:, 1), v(:, 2), 7, colors(4, :), 'filled', 'MarkerFaceAlpha', .4, ...
                'MarkerEdgeColor', 'none');
            limits = [min(v(:)) max(v(:))];
            padding = .04*diff(limits);
            limits = limits+[-padding padding];
            plot(ax, limits, limits, 'k-', 'LineWidth', .9);
            xlim(ax, limits);
            ylim(ax, limits);
            signed_ticks(ax, 'xy');
            xlabel(ax, 'NSE, five parameters [-]');
            ylabel(ax, 'NSE, expt only [-]');
        end
        panel(ax, char(96+k), '');
        set(ax, 'FontSize', 10);
        ax.XLabel.FontSize = 10;
        ax.YLabel.FontSize = 10;
        ax.XTickLabelRotation = 0;
    end
    f.UserData = struct('validation_parameter_vectors', 100, 'cells', 1131, ...
        'capacity_paired_seeds', 3, 'test_mae', D.extra_test_mae, 'capacity_gap', ...
        D.extra_capacity_gap, 'local_gap', D.extra_local_gap, 'reduced_pair', ...
        D.extra_reduced_pair);
    save_figure(f, out, 'Figure_S9');
end

function P = palette()
    % Labels and colors shared by the other figures.
    P.teal = [.20 .40 .51];
    P.rust = [.70 .36 .18];
    P.methods = {'SCE-UA', 'dPL^{local}', 'dPL^g', 'dPL^{ug}', 'Nearest donor'};
    P.method_colors = [.24 .47 .56; .61 .48 .31; .78 .37 .25; .43 .61 .44; .54 .44 .57];
    P.surrogates = {'S_C', 'S_{ref}', 'S_{ref-full}'};
    P.surrogate_colors = [.74 .42 .35; .31 .49 .57; .44 .51 .44];
end

function S = figure_style(root)
    % Panel positions, colors and labels of Figures 6-9.
    S = jsondecode(fileread(fullfile(root, 'input', 'assets', 'figure_style.json')));
    names = fieldnames(S.colors);
    for k = 1:numel(names)
        S.colors.(names{k}) = reshape(S.colors.(names{k}), 1, 3);
    end
end

function f = canvas(w, h)
    f = figure('Units', 'inches', 'Position', [1 1 w h], 'Color', 'w', 'Visible', 'off', ...
        'Renderer', 'painters');
end

function panel(ax, letter, label)
    box(ax, 'on');
    title(ax, [letter '  ' label], 'FontSize', 12, 'FontWeight', 'bold', ...
        'HorizontalAlignment', 'left');
    ax.TitleHorizontalAlignment = 'left';
end

function finish_figure(f)
    % Use one font for all text and leave a small margin for text near the figure edge.
    drawnow;
    set(findall(f, '-property', 'FontName'), 'FontName', get(groot, 'defaultAxesFontName'));
    parts = [findall(f, 'Type', 'axes'); findall(f, 'Type', 'legend'); ...
        findall(f, 'Type', 'colorbar'); findall(f, 'Type', 'textboxshape')];
    set(parts, 'Units', 'inches');
    f.Position(4) = f.Position(4)+.10;
    for k = 1:numel(parts)
        parts(k).Position(2) = parts(k).Position(2)+.03;
    end
    sz = f.Position(3:4);
    set(f, 'PaperUnits', 'inches', 'PaperPosition', [0 0 sz], 'PaperSize', sz);
end

function save_figure(f, out, name)
    finish_figure(f);
    exportgraphics(f, fullfile(out, [name '.png']), 'Resolution', 450, 'BackgroundColor', ...
        'white');
    savefig(f, fullfile(out, [name '.fig']));
    close(f);
    fprintf('Saved %s\n', name);
end

function y = signed_log(x)
    % Signed logarithm for values with long negative tails.
    y = sign(x).*log10(1+abs(x)/.1);
end

function signed_ticks(ax, directions)
    % Label signed-log axes with the original values.
    ticks = [-1e8 -1e6 -1e4 -100 -10 -1 -.1 0 .1 1 10 100 1e4 1e6 1e8];
    for direction = directions
        if direction == 'x'
            lim = xlim(ax);
        else
            lim = ylim(ax);
        end
        if lim(2)>.5 && lim(2)<1.06
            lim(2) = 1.06;
            if direction == 'x'
                xlim(ax, lim);
            else
                ylim(ax, lim);
            end
        end
        keep = signed_log(ticks) >= lim(1)&signed_log(ticks) <= lim(2);
        t = ticks(keep);
        if any(abs(t) == 1)
            t = t(abs(t)~=.1);
        end
        if numel(t)>7
            t = t(1:2:end);
            if ~any(t == 0)
                t = sort([t 0]);
            end
        end
        if direction == 'x'
            set(ax, 'XTick', signed_log(t), 'XTickLabel', compose('%g', t));
        else
            set(ax, 'YTick', signed_log(t), 'YTickLabel', compose('%g', t));
        end
    end
end

function plot_cdf(ax, x, color, label, signed)
    x = sort(x(isfinite(x)));
    y = (1:numel(x))'/numel(x);
    if signed
        x = signed_log(x);
    end
    plot(ax, x, y, 'Color', color, 'LineWidth', 1.2, 'DisplayName', label);
    ylim(ax, [0 1]);
    box(ax, 'on');
end

function c = land_colors()
    c = interp1([0 .22 .48 .74 1], ...
        [.56 .33 .12; .79 .61 .29; .87 .82 .51; .38 .61 .61; .18 .38 .47], linspace(0, 1, 256));
end

function cell_map(ax, D, v, lim, cmap, label)
    % Draw one value per 0.05-degree cell.
    x = D.lon(:);
    y = D.lat(:);
    xx = [x-.025 x+.025 x+.025 x-.025]';
    yy = [y-.025 y-.025 y+.025 y+.025]';
    patch(ax, xx, yy, repmat(v(:)', 4, 1), 'EdgeColor', [.25 .25 .25], 'LineWidth', .12);
    colormap(ax, cmap);
    clim(ax, lim);
    axis(ax, 'equal');
    xlim(ax, [min(x)-.08 max(x)+.08]);
    ylim(ax, [min(y)-.08 max(y)+.08]);
    set(ax, 'XTickLabel', [], 'YTickLabel', []);
    box(ax, 'on');
    p = ax.Position;
    fig = ancestor(ax, 'figure');
    oldUnits = fig.Units;
    fig.Units = 'inches';
    fs = fig.Position;
    fig.Units = oldUnits;
    target = p(3)*fs(3)/fs(4)*(max(y)-min(y)+.16)/(max(x)-min(x)+.16);
    p(2) = p(2)+(p(4)-target)/2;
    p(4) = target;
    axis(ax, 'normal');
    ax.Position = p;
    cb = colorbar(ax, 'southoutside');
    ax.Position = p;
    cb.Position = [p(1)+p(3)*.10 p(2)+p(4)*.070 p(3)*.55 .012];
    cb.FontSize = 6;
    cb.Label.String = '';
    text(ax, .10, .130, label, 'Units', 'normalized', 'FontSize', 7, 'VerticalAlignment', ...
        'bottom');
    cb.Ticks = linspace(lim(1), lim(2), 3);
end

function counts = hex_bins(ax, x, y, extent, nx)
    % Draw point counts on two staggered lattices, with nearest-center assignment in
    % hexagon distance. extent holds the lower and upper limits of x and y.
    lower = extent(1, :);
    span = diff(extent);
    good = isfinite(x)&isfinite(y)&x >= lower(1)&x <= extent(2, 1)&y >= lower(2)&y <= extent(2, 2);
    x = x(good);
    y = y(good);
    ny = floor(nx/sqrt(3));
    dx = span(1)/nx;
    dy = span(2)/ny;
    ix = (x-lower(1))/dx;
    iy = (y-lower(2))/dy;
    i1 = round(ix);
    j1 = round(iy);
    i2 = floor(ix);
    j2 = floor(iy);
    first = (ix-i1).^2+3*(iy-j1).^2 < (ix-i2-.5).^2+3*(iy-j2-.5).^2;
    valid1 = first&i1 >= 0&i1 <= nx&j1 >= 0&j1 <= ny;
    valid2 = ~first&i2 >= 0&i2<nx&j2 >= 0&j2<ny;
    n1 = accumarray([i1(valid1)+1 j1(valid1)+1], 1, [nx+1 ny+1]);
    n2 = accumarray([i2(valid2)+1 j2(valid2)+1], 1, [nx ny]);
    [a, b] = ndgrid(0:nx, 0:ny);
    [c, d] = ndgrid((0:nx-1)+.5, (0:ny-1)+.5);
    xx = [a(:); c(:)]*dx+lower(1);
    yy = [b(:); d(:)]*dy+lower(2);
    counts = [n1(:); n2(:)];
    use = counts>0;
    xx = xx(use)';
    yy = yy(use)';
    counts = counts(use)';
    vx = dx*[.5 .5 0 -.5 -.5 0]';
    vy = dy/3*[-.5 .5 1 .5 -.5 -1]';
    patch(ax, vx+xx, vy+yy, repmat(counts, 6, 1), 'EdgeColor', 'none');
end

function hex_density(ax, x, y)
    lim = [-30 1];
    counts = hex_bins(ax, x, y, [lim' lim'], 55);
    hold(ax, 'on');
    plot(ax, lim, lim, 'k-', 'LineWidth', 1);
    set(ax, 'YDir', 'normal', 'Color', 'w', 'ColorScale', 'log');
    xlim(ax, lim);
    ylim(ax, lim);
    axis(ax, 'square');
    box(ax, 'on');
    colormap(ax, interp1([0 1], [.94 .91 .85; .36 .25 .14], linspace(0, 1, 256)));
    clim(ax, [1 max(10, max(counts))]);
    p = ax.Position;
    cb = colorbar(ax);
    ax.Position = p;
    cb.Position = [p(1)+p(3)+.006 p(2) .008 p(4)];
    cb.FontSize = 6.5;
    cb.Label.String = 'Point density';
    cb.Label.FontSize = 7;
end

function f = styled_canvas(spec)
    sz = spec.inches(:)';
    f = figure('Units', 'inches', 'Position', [1 1 sz], 'Visible', 'off', 'Color', 'w', ...
        'Renderer', 'opengl');
    set(f, 'PaperUnits', 'inches', 'PaperPosition', [0 0 sz], 'PaperSize', sz, ...
        'InvertHardcopy', 'off');
end

function ax = styled_axes(f, position, sz, tag)
    ax = axes(f, 'Units', 'normalized', 'Position', position, 'FontSize', ...
        sz, 'LineWidth', .9, 'TickDir', 'in', 'Box', 'on', 'Layer', 'top', 'Tag', tag);
    ax.PositionConstraint = 'innerposition';
end

function styled_cdf(ax, v, color, width, label)
    v = sort(v(isfinite(v)));
    plot(ax, [v(1); v(:)], (0:numel(v))'/numel(v), 'Color', color, 'LineWidth', width, ...
        'DisplayName', label);
end

function cmap = color_scale(anchors, n)
    cmap = interp1(linspace(0, 1, size(anchors, 1)), anchors, linspace(0, 1, n));
end

function styled_map(ax, D, v, limits, cmap, S)
    x = D.lon(:);
    y = D.lat(:);
    xx = [x-.025 x+.025 x+.025 x-.025]';
    yy = [y-.025 y-.025 y+.025 y+.025]';
    patch(ax, xx, yy, repmat(v(:)', 4, 1), 'FaceColor', 'flat', 'EdgeColor', [34 34 34]/255, ...
        'LineWidth', .22, 'Tag', 'CellValues');
    colormap(ax, cmap);
    clim(ax, limits);
    set(ax, 'XLim', S.map_xlim, 'YLim', S.map_ylim, 'XTick', S.tick_lon, 'YTick', ...
        S.tick_lat, 'XTickLabel', [], 'YTickLabel', [], 'TickLength', [.012 .012]);
end

function ins = inset_axes(ax, relative, tag, S)
    p = ax.Position;
    pos = [p(1)+relative(1)*p(3), p(2)+relative(2)*p(4), relative(3)*p(3), relative(4)*p(4)];
    if contains(tag, 'scatter')
        f = ancestor(ax, 'figure');
        sz = f.Position(3:4);
        side = min(pos(3:4).*sz);
        target = side./sz;
        pos(1:2) = pos(1:2)+(pos(3:4)-target)/2;
        pos(3:4) = target;
    end
    ins = styled_axes(ancestor(ax, 'figure'), pos, 6, tag);
    ins.LineWidth = .65;
    ins.TickLength = [.018 .018];
end

function styled_scatter(ax, x, y, color, xlab, ylab, limits, ticks, alpha)
    hold(ax, 'on');
    scatter(ax, max(x, limits(1)), max(y, limits(1)), 6.5, color, 'filled', ...
        'MarkerFaceAlpha', alpha, 'MarkerEdgeColor', 'none');
    plot(ax, limits, limits, 'k-', 'LineWidth', .9);
    set(ax, 'XLim', limits, 'YLim', limits, 'XTick', ticks, 'YTick', ticks);
    xlabel(ax, xlab, 'FontSize', 6.8);
    ylabel(ax, ylab, 'FontSize', 6.8);
end

function panel_letter(f, ax, letter, name, S)
    p = ax.Position;
    label = letter;
    if ~isempty(name)
        label = [letter '  ' name];
    end
    annotation(f, 'textbox', [p(1)-.012 p(2)+p(4)+.012 .20 .05], 'String', label, ...
        'LineStyle', 'none', 'FontSize', 14, 'FontWeight', 'bold', ...
        'Margin', 0, 'VerticalAlignment', 'bottom', 'Interpreter', 'tex');
end

function styled_colorbar(ax, limits, cmap, ticks, label, extend, S)
    p = ax.Position;
    r = S.colorbar;
    pos = [p(1)+r(1)*p(3), p(2)+r(2)*p(4), r(3)*p(3), r(4)*p(4)];
    cb = axes(ancestor(ax, 'figure'), 'Position', pos, 'Visible', 'off', 'Tag', ...
        [ax.Tag '_colorbar']);
    hold(cb, 'on');
    n = size(cmap, 1);
    for j = 1:n
        patch(cb, [(j-1)/n j/n j/n (j-1)/n], [0 0 1 1], cmap(j, :), 'EdgeColor', 'none');
    end
    if extend
        patch(cb, [-.05 0 0], [.5 0 1], cmap(1, :), 'EdgeColor', 'none');
        patch(cb, [1 1.05 1], [0 .5 1], cmap(end, :), 'EdgeColor', 'none');
        plot(cb, [0 -.05 0 1 1.05 1 0], [0 .5 1 1 .5 0 0], 'k-', 'LineWidth', .8);
        xlim(cb, [-.05 1.05]);
    else
        plot(cb, [0 0 1 1 0], [0 1 1 0 0], 'k-', 'LineWidth', .8);
        xlim(cb, [0 1]);
    end
    ylim(cb, [0 1]);
    for k = 1:numel(ticks)
        x = (ticks(k)-limits(1))/diff(limits);
        plot(cb, [x x], [0 .20], 'k-', 'LineWidth', .65);
        text(cb, x, -.35, sprintf('%g', ticks(k)), 'FontSize', 6.6, ...
            'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', 'Clipping', 'off');
    end
    text(cb, .5, 1.15, label, 'FontSize', 7.2, 'HorizontalAlignment', ...
        'center', 'VerticalAlignment', 'bottom', 'Interpreter', 'tex', 'Clipping', 'off');
end

function styled_export(f, out, name, extension)
    finish_figure(f);
    if strcmp(extension, 'jpg')
        device = '-djpeg';
    else
        device = '-dpng';
    end
    print(f, fullfile(out, [name '.' extension]), device, '-r600');
    savefig(f, fullfile(out, [name '.fig']));
    close(f);
    fprintf('Saved %s\n', name);
end
