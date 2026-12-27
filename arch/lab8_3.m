model_name = 'eighth_lab';
solver_opts = {'RelTol', '1e-6', 'AbsTol', '1e-8', 'MaxStep', '0.01'};

% x'' = amp*sin(t+phase) - a*x' - b*x - c*x^3
params = [256, 0,    3.2,   256, 0;
          1,   pi/2, 0.128, 0.4, 0.02;
          7.5, pi/2, 0.05,  0,   1];

ic_sets    = {[2 0; -1 0; -1.01 0], [10 0; 11 0; 11.1 0], [5.04 0; 5.06 0; 5.05 0]};
stop_times = [20, 100, 100];
letters    = {'а', 'б', 'в'};
colors     = {'b', 'r', 'g'};
linestyles = {'-', '--', '-'};      % разные стили — чтобы кривые не перекрывались
linewidths = [1.6, 1.8, 1.4];

for eq_num = 1:3
    amp   = params(eq_num, 1);
    phase = params(eq_num, 2);
    a     = params(eq_num, 3);
    b     = params(eq_num, 4);
    c     = params(eq_num, 5);
    stop_time = stop_times(eq_num);
    ic_list   = ic_sets{eq_num};

    % передаём коэффициенты в базовое рабочее пространство для Simulink
    assignin('base', 'amp',   amp);
    assignin('base', 'phase', phase);
    assignin('base', 'a',     a);
    assignin('base', 'b',     b);
    assignin('base', 'c',     c);

    figure('Name', sprintf('Уравнение %d', eq_num), 'Color', 'w');
    hold on;
    for k = 1:3
        assignin('base', 'x0', ic_list(k,1));
        assignin('base', 'v0', ic_list(k,2));
        sim_out = sim(model_name, 'StopTime', num2str(stop_time), solver_opts{:});

        plot(sim_out.tout, sim_out.x, ...
            'Color', colors{k}, 'LineStyle', linestyles{k}, ...
            'LineWidth', linewidths(k), ...
            'DisplayName', sprintf('%s: x(0)=%g, x''(0)=%g', ...
                                   letters{k}, ic_list(k,1), ic_list(k,2)));

        fprintf('Упражнение %d%s: x(%d) = %.5f\n', eq_num, letters{k}, stop_time, sim_out.x(end));
    end
    hold off; grid on;
    title(sprintf('Уравнение %d: три случая начальных условий', eq_num));
    xlabel('t'); ylabel('x');
    xlim([0 stop_time]);
    legend('Location', 'best');
end