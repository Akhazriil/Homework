%% Задание 4: полёт шара для углов 30, 45, 60
clear; clc; close all;
cd('C:\Users\reino\Desktop\Учёба\Homework\arch')

alpha_list = [30 45 60];      % три угла
v0 = 10;
N  = numel(alpha_list);

T = cell(1,N); X = cell(1,N); Y = cell(1,N);

for k = 1:N
    alpha_deg = alpha_list(k);
    alpha = pi*alpha_deg/180;
    vx0 = v0*cos(alpha);
    vy0 = v0*sin(alpha);

    assignin('base', 'vx0', vx0);
    assignin('base', 'vy0', vy0);

    simOut = sim('fourth_lab', 'StopTime', '2');

    T{k} = simOut.tout;
    X{k} = get_sig(simOut, 'x1');
    Y{k} = get_sig(simOut, 'y1');
end

colors = lines(N);

% ---------- Дальность ----------
figure('Color','w'); hold on; grid on
for k = 1:N
    plot(T{k}, X{k}, 'LineWidth', 2, 'Color', colors(k,:), ...
        'DisplayName', sprintf('%d°', alpha_list(k)));
end
xlabel('t, с'); ylabel('x(t), м')
title('Дальность x(t) для углов 30°, 45°, 60°')
legend('Location','best')

% ---------- Высота ----------
figure('Color','w'); hold on; grid on
for k = 1:N
    plot(T{k}, Y{k}, 'LineWidth', 2, 'Color', colors(k,:), ...
        'DisplayName', sprintf('%d°', alpha_list(k)));
end
yline(0, 'k--', 'LineWidth', 1.5);
ylim([-1, max(cellfun(@max,Y)) + 1]);
xlabel('t, с'); ylabel('y(t), м')
title('Высота y(t) для углов 30°, 45°, 60°')
legend('Location','best')

% ---------- Траектория ----------
figure('Color','w'); hold on; grid on
for k = 1:N
    plot(X{k}, Y{k}, 'LineWidth', 2, 'Color', colors(k,:), ...
        'DisplayName', sprintf('%d°', alpha_list(k)));
end
yline(0, 'k-', 'LineWidth', 2);
xlim([0, max(cellfun(@max,X)) + 1]);
ylim([-1, max(cellfun(@max,Y)) + 1]);
xlabel('x, м'); ylabel('y, м')
title('Траектории для углов 30°, 45°, 60°')
legend('Location','best')
axis equal

%% вспомогательная функция
function v = get_sig(simOut, name)
    if any(strcmp(simOut.who, name))
        v = simOut.get(name);
    else
        v = evalin('base', name);
    end
    if isa(v,'timeseries'), v = v.Data; end
    v = v(:);
end