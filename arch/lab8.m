model_name = 'eighth_lab';
solver_opts = {'RelTol', '1e-6', 'AbsTol', '1e-8', 'MaxStep', '0.01'};

% приведённые коэффициенты: x'' = amp*sin(t+phase) - a*x' - b*x - c*x^3
% второе уравнение методички поделено на 2.5
params = [256, 0,    3.2,   256, 0;
          1,   pi/2, 0.128, 0.4, 0.02;
          7.5, pi/2, 0.05,  0,   1];

ic_sets = {[2 0; -1 0; -1.01 0], [10 0; 11 0; 11.1 0], [0 0; 5 0; -5.05 0]};
stop_times = [20, 100, 100];
letters = {'а', 'б', 'в'};

for eq_num = 1:3
    amp   = params(eq_num, 1);
    phase = params(eq_num, 2);
    a     = params(eq_num, 3);
    b     = params(eq_num, 4);
    c     = params(eq_num, 5);
    stop_time = stop_times(eq_num);
    ic_list = ic_sets{eq_num};

    figure('Name', sprintf('Уравнение %d', eq_num), 'Color', 'w');
    for k = 1:3
        x0 = ic_list(k, 1);
        v0 = ic_list(k, 2);
        sim_out = sim(model_name, 'StopTime', num2str(stop_time), solver_opts{:});

        subplot(3, 1, k);
        plot(sim_out.tout, sim_out.x, 'b-', 'LineWidth', 1.2);
        grid on;
        title(sprintf('Упражнение %d%s: x(0) = %g, x''(0) = %g', eq_num, letters{k}, x0, v0));
        xlabel('t');
        ylabel('x');
        xlim([0 stop_time]);

        fprintf('Упражнение %d%s: x(%d) = %.5f\n', eq_num, letters{k}, stop_time, sim_out.x(end));
    end
end