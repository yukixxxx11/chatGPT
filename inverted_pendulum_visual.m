function results = inverted_pendulum_visual(varargin)
%INVERTED_PENDULUM_VISUAL 見やすい台車付き倒立振子シミュレーション。
%
%   results = inverted_pendulum_visual()
%   results = inverted_pendulum_visual('InitialAngleDeg', 12, 'SaveGif', true)
%
%   特徴:
%     1. 非線形モデルを ode45 でシミュレーションします。
%     2. LQR で倒立姿勢 theta = 0 を安定化します。
%     3. 台車・振子・入力矢印・軌跡・状態グラフを同時に描画します。
%     4. Control System Toolbox がない場合は、事前計算済みゲインを使います。
%
%   状態ベクトルは [x; x_dot; theta; theta_dot] です。
%   theta = 0 が直立で、正方向は反時計回りです。

cfg = makeConfig(varargin{:});
ctrl = makeController(cfg);

[t, x] = simulateSystem(cfg, ctrl);
u = computeInputHistory(x, ctrl, cfg);
energy = computeEnergy(x, cfg);

results = struct('t', t, 'x', x, 'u', u, 'energy', energy, 'config', cfg, 'controller', ctrl);

if cfg.animate
    animateResult(results);
end
end

function cfg = makeConfig(varargin)
    cfg = struct();

    % --- 物理パラメータ ---
    cfg.M = 1.00;             % 台車質量 [kg]
    cfg.m = 0.20;             % 振子質量 [kg]
    cfg.l = 0.60;             % 支点から重心までの距離 [m]
    cfg.g = 9.81;             % 重力加速度 [m/s^2]
    cfg.b = 0.08;             % 台車の粘性摩擦 [N s/m]
    cfg.uMax = 18.0;          % 入力飽和 [N]

    % --- シミュレーション設定 ---
    cfg.tEnd = 12.0;          % 終了時刻 [s]
    cfg.initialAngleDeg = 13; % 初期角度 [deg]
    cfg.initialCartX = 0.0;   % 初期台車位置 [m]
    cfg.frameRate = 50;       % アニメーション FPS
    cfg.playbackSpeed = 1.0;  % 1: 実時間、2: 2倍速
    cfg.animate = true;
    cfg.saveGif = false;
    cfg.gifFile = 'inverted_pendulum_visual.gif';

    % --- 描画設定 ---
    cfg.cartWidth = 0.52;
    cfg.cartHeight = 0.24;
    cfg.wheelRadius = 0.055;
    cfg.trackHalfWidth = 2.6;
    cfg.traceLength = 260;

    % --- LQR 重み ---
    cfg.Q = diag([1.8, 0.5, 38.0, 1.8]);
    cfg.R = 0.18;

    if mod(numel(varargin), 2) ~= 0
        error('オプションは Name, Value のペアで指定してください。');
    end

    for k = 1:2:numel(varargin)
        name = varargin{k};
        value = varargin{k + 1};
        if ~ischar(name) && ~isstring(name)
            error('オプション名は文字列で指定してください。');
        end
        key = lower(char(name));
        switch key
            case 'initialangledeg'
                cfg.initialAngleDeg = value;
            case 'tend'
                cfg.tEnd = value;
            case 'framerate'
                cfg.frameRate = value;
            case 'playbackspeed'
                cfg.playbackSpeed = value;
            case 'animate'
                cfg.animate = logical(value);
            case 'savegif'
                cfg.saveGif = logical(value);
            case 'giffile'
                cfg.gifFile = char(value);
            case 'umax'
                cfg.uMax = value;
            otherwise
                error('未対応のオプションです: %s', char(name));
        end
    end

    cfg.x0 = [cfg.initialCartX; 0; deg2rad(cfg.initialAngleDeg); 0];
end

function ctrl = makeController(cfg)
    % 直立近傍で線形化したモデル: dx = A*x + B*u
    A = [0, 1, 0, 0;
         0, -cfg.b / cfg.M, -(cfg.m * cfg.g) / cfg.M, 0;
         0, 0, 0, 1;
         0, cfg.b / (cfg.M * cfg.l), (cfg.M + cfg.m) * cfg.g / (cfg.M * cfg.l), 0];
    B = [0; 1 / cfg.M; 0; -1 / (cfg.M * cfg.l)];

    if exist('lqr', 'file') == 2
        K = lqr(A, B, cfg.Q, cfg.R);
        source = 'lqr';
    else
        % 上の A, B, Q, R から事前計算したゲインです。
        % u = -K*x として使います。
        K = [-3.1623, -4.4230, -35.9801, -6.9345];
        source = 'precomputed';
    end

    ctrl = struct('A', A, 'B', B, 'K', K, 'source', source);
end

function [t, x] = simulateSystem(cfg, ctrl)
    odeOptions = odeset('RelTol', 1e-8, 'AbsTol', 1e-10, 'MaxStep', 0.02);
    dynamics = @(~, state) cartPendulumDynamics(state, cfg, ctrl);
    [t, x] = ode45(dynamics, [0 cfg.tEnd], cfg.x0, odeOptions);
end

function dx = cartPendulumDynamics(x, cfg, ctrl)
    posDot = x(2);
    theta = wrapToPiLocal(x(3));
    thetaDot = x(4);

    u = controlLaw(x, ctrl, cfg);
    s = sin(theta);
    c = cos(theta);
    denominator = cfg.M + cfg.m * s^2;

    xDoubleDot = (u - cfg.b * posDot + cfg.m * cfg.l * thetaDot^2 * s - cfg.m * cfg.g * s * c) / denominator;
    thetaDoubleDot = ((cfg.M + cfg.m) * cfg.g * s - c * (u - cfg.b * posDot + cfg.m * cfg.l * thetaDot^2 * s)) ...
                     / (cfg.l * denominator);

    dx = [posDot; xDoubleDot; thetaDot; thetaDoubleDot];
end

function u = controlLaw(x, ctrl, cfg)
    regulationState = [x(1); x(2); wrapToPiLocal(x(3)); x(4)];
    rawInput = -ctrl.K * regulationState;
    u = clamp(rawInput, -cfg.uMax, cfg.uMax);
end

function u = computeInputHistory(x, ctrl, cfg)
    u = zeros(size(x, 1), 1);
    for k = 1:size(x, 1)
        u(k) = controlLaw(x(k, :).', ctrl, cfg);
    end
end

function energy = computeEnergy(x, cfg)
    theta = x(:, 3);
    xDot = x(:, 2);
    thetaDot = x(:, 4);

    bobVx = xDot + cfg.l * cos(theta) .* thetaDot;
    bobVy = -cfg.l * sin(theta) .* thetaDot;
    kineticCart = 0.5 * cfg.M * xDot.^2;
    kineticBob = 0.5 * cfg.m * (bobVx.^2 + bobVy.^2);
    potential = cfg.m * cfg.g * cfg.l * cos(theta);
    energy = kineticCart + kineticBob + potential;
end

function animateResult(results)
    t = results.t;
    x = results.x;
    u = results.u;
    cfg = results.config;
    ctrl = results.controller;

    frameT = 0:(1 / cfg.frameRate):cfg.tEnd;
    frameX = interp1(t, x, frameT, 'pchip');
    frameU = interp1(t, u, frameT, 'pchip');

    colors = makeColors();
    fig = figure('Name', 'Inverted Pendulum Visual Simulation', ...
                 'NumberTitle', 'off', ...
                 'Color', colors.background, ...
                 'Renderer', 'opengl');
    fig.Position = [80, 80, 1180, 720];

    layout = tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
    title(layout, sprintf('倒立振子シミュレーション  |  controller: %s  |  K = [%s]', ...
          ctrl.source, sprintf('%+.2f ', ctrl.K)), 'FontWeight', 'bold');

    axWorld = nexttile(layout, [2 1]);
    setupWorldAxis(axWorld, cfg, colors);
    world = createWorldObjects(axWorld, cfg, colors, frameX(1, :).', frameU(1));

    axTheta = nexttile(layout);
    thetaDeg = rad2deg(wrapToPiLocal(x(:, 3)));
    thetaPlot = createTimePlot(axTheta, t, thetaDeg, frameT(1), thetaDeg(1), ...
                               colors.red, '振子角度', '\theta [deg]');
    yline(axTheta, 0, '--', '直立', 'Color', colors.darkGray);

    axState = nexttile(layout);
    yyaxis(axState, 'left');
    posPlot = createTimePlot(axState, t, x(:, 1), frameT(1), x(1, 1), ...
                             colors.blue, '台車位置と制御入力', 'x [m]');
    yyaxis(axState, 'right');
    forcePlot = createTimePlot(axState, t, u, frameT(1), u(1), ...
                               colors.green, '台車位置と制御入力', 'u [N]');
    ylim(axState, 1.15 * [-cfg.uMax cfg.uMax]);
    legend(axState, [posPlot.line, forcePlot.line], {'x [m]', 'u [N]'}, 'Location', 'best');

    if cfg.saveGif && exist(cfg.gifFile, 'file') == 2
        delete(cfg.gifFile);
    end

    timerStart = tic;
    for k = 1:numel(frameT)
        if ~ishandle(fig)
            break;
        end

        updateWorldObjects(world, cfg, frameX(k, :).', frameU(k), frameT(k));
        updateMarker(thetaPlot, frameT(k), rad2deg(wrapToPiLocal(frameX(k, 3))));
        updateMarker(posPlot, frameT(k), frameX(k, 1));
        updateMarker(forcePlot, frameT(k), frameU(k));

        drawnow limitrate;

        if cfg.saveGif
            appendGifFrame(fig, cfg.gifFile, k, cfg.frameRate);
        end

        targetElapsed = frameT(k) / cfg.playbackSpeed;
        pause(max(0, targetElapsed - toc(timerStart)));
    end
end

function colors = makeColors()
    colors.background = [0.97 0.98 1.00];
    colors.panel = [0.92 0.96 1.00];
    colors.blue = [0.12 0.47 0.71];
    colors.orange = [0.95 0.42 0.10];
    colors.red = [0.84 0.15 0.16];
    colors.green = [0.17 0.63 0.17];
    colors.purple = [0.49 0.18 0.56];
    colors.darkGray = [0.20 0.20 0.20];
    colors.lightGray = [0.75 0.75 0.75];
end

function setupWorldAxis(ax, cfg, colors)
    hold(ax, 'on');
    grid(ax, 'on');
    axis(ax, 'equal');
    ax.Color = colors.panel;
    ax.GridAlpha = 0.22;
    xlabel(ax, '台車位置 x [m]');
    ylabel(ax, '高さ [m]');
    xlim(ax, [-cfg.trackHalfWidth cfg.trackHalfWidth]);
    ylim(ax, [-0.36 1.45]);
    title(ax, 'アニメーション');

    plot(ax, [-cfg.trackHalfWidth cfg.trackHalfWidth], [0 0], 'Color', colors.darkGray, 'LineWidth', 2.2);
    plot(ax, [-cfg.trackHalfWidth cfg.trackHalfWidth], [-0.18 -0.18], '--', 'Color', colors.lightGray);
    for tick = -cfg.trackHalfWidth:0.25:cfg.trackHalfWidth
        plot(ax, [tick tick], [-0.205 -0.18], 'Color', colors.lightGray);
    end
end

function world = createWorldObjects(ax, cfg, colors, state, inputForce)
    xCart = state(1);
    theta = state(3);
    [tipX, tipY] = pendulumTip(xCart, theta, cfg);

    world.cart = rectangle(ax, 'Position', cartPosition(xCart, cfg), ...
                           'Curvature', 0.15, 'FaceColor', colors.blue, 'EdgeColor', 'none');
    world.leftWheel = rectangle(ax, 'Position', wheelPosition(xCart, -0.17, cfg), ...
                                'Curvature', 1, 'FaceColor', colors.darkGray, 'EdgeColor', 'none');
    world.rightWheel = rectangle(ax, 'Position', wheelPosition(xCart, 0.17, cfg), ...
                                 'Curvature', 1, 'FaceColor', colors.darkGray, 'EdgeColor', 'none');
    world.rodShadow = plot(ax, [xCart tipX] + 0.018, [0 tipY] - 0.018, 'LineWidth', 8, 'Color', [0.70 0.70 0.70]);
    world.rod = plot(ax, [xCart tipX], [0 tipY], 'LineWidth', 7, 'Color', colors.orange);
    world.bob = plot(ax, tipX, tipY, 'o', 'MarkerSize', 26, 'MarkerFaceColor', colors.red, ...
                     'MarkerEdgeColor', 'white', 'LineWidth', 1.5);
    world.pivot = plot(ax, xCart, 0, 'ko', 'MarkerSize', 9, 'MarkerFaceColor', 'k');
    world.trace = animatedline(ax, 'Color', colors.purple, 'LineWidth', 1.5, 'MaximumNumPoints', cfg.traceLength);
    world.force = quiver(ax, xCart, -0.30, inputForce / cfg.uMax * 0.55, 0, 0, ...
                         'LineWidth', 2.2, 'MaxHeadSize', 2.8, 'Color', colors.green);
    world.status = text(ax, -cfg.trackHalfWidth + 0.10, 1.25, '', ...
                        'FontSize', 11, 'FontWeight', 'bold', 'BackgroundColor', 'white', ...
                        'EdgeColor', [0.85 0.85 0.85], 'Margin', 7);
end

function updateWorldObjects(world, cfg, state, inputForce, currentTime)
    xCart = state(1);
    theta = wrapToPiLocal(state(3));
    [tipX, tipY] = pendulumTip(xCart, theta, cfg);

    world.cart.Position = cartPosition(xCart, cfg);
    world.leftWheel.Position = wheelPosition(xCart, -0.17, cfg);
    world.rightWheel.Position = wheelPosition(xCart, 0.17, cfg);
    world.rodShadow.XData = [xCart tipX] + 0.018;
    world.rodShadow.YData = [0 tipY] - 0.018;
    world.rod.XData = [xCart tipX];
    world.rod.YData = [0 tipY];
    world.bob.XData = tipX;
    world.bob.YData = tipY;
    world.pivot.XData = xCart;
    world.pivot.YData = 0;
    addpoints(world.trace, tipX, tipY);
    world.force.XData = xCart;
    world.force.YData = -0.30;
    world.force.UData = inputForce / cfg.uMax * 0.55;
    world.force.VData = 0;
    world.status.String = sprintf('t = %5.2f s\n\theta = %+6.2f deg\nx = %+6.3f m\nu = %+6.2f N', ...
                                  currentTime, rad2deg(theta), xCart, inputForce);
end

function plotPack = createTimePlot(ax, t, y, currentT, currentY, color, plotTitle, yLabel)
    hold(ax, 'on');
    grid(ax, 'on');
    plotPack.line = plot(ax, t, y, 'LineWidth', 1.8, 'Color', color);
    plotPack.marker = plot(ax, currentT, currentY, 'o', 'MarkerSize', 7, ...
                           'MarkerFaceColor', color, 'MarkerEdgeColor', 'white', 'LineWidth', 1.2);
    xlabel(ax, '時間 [s]');
    ylabel(ax, yLabel);
    title(ax, plotTitle);
    xlim(ax, [t(1) t(end)]);
    if max(y) > min(y)
        margin = 0.10 * (max(y) - min(y));
        ylim(ax, [min(y) - margin, max(y) + margin]);
    end
end

function updateMarker(plotPack, xValue, yValue)
    plotPack.marker.XData = xValue;
    plotPack.marker.YData = yValue;
end

function appendGifFrame(fig, gifFile, frameIndex, frameRate)
    frame = getframe(fig);
    [indexedImage, colorMap] = rgb2ind(frame2im(frame), 256);
    if frameIndex == 1
        imwrite(indexedImage, colorMap, gifFile, 'gif', 'LoopCount', inf, 'DelayTime', 1 / frameRate);
    else
        imwrite(indexedImage, colorMap, gifFile, 'gif', 'WriteMode', 'append', 'DelayTime', 1 / frameRate);
    end
end

function position = cartPosition(xCart, cfg)
    position = [xCart - cfg.cartWidth / 2, -cfg.cartHeight / 2, cfg.cartWidth, cfg.cartHeight];
end

function position = wheelPosition(xCart, offset, cfg)
    diameter = 2 * cfg.wheelRadius;
    position = [xCart + offset - cfg.wheelRadius, -cfg.cartHeight / 2 - cfg.wheelRadius, diameter, diameter];
end

function [tipX, tipY] = pendulumTip(xCart, theta, cfg)
    tipX = xCart + cfg.l * sin(theta);
    tipY = cfg.l * cos(theta);
end

function y = clamp(x, lowerLimit, upperLimit)
    y = min(max(x, lowerLimit), upperLimit);
end

function theta = wrapToPiLocal(theta)
    theta = mod(theta + pi, 2 * pi) - pi;
end
