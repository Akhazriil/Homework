%% Задание 4: полёт шара
clear; clc; close all;
cd('C:\Users\reino\Desktop\Учеба\Homework\arch')

alpha_deg = 30;                      % угол в градусах
v0 = 10;

alpha = pi*alpha_deg/180;
vx0 = v0*cos(alpha);
vy0 = v0*sin(alpha);

assignin('base', 'vx0', vx0);
assignin('base', 'vy0', vy0);

simOut = sim('fourth_lab', 'StopTime', '2');

t  = simOut.tout;
x  = get_sig(simOut, 'x1');
y  = get_sig(simOut, 'y1');

% --- График дальности ---
figure('Color','w')
plot(t, x, 'LineWidth', 2); grid on
xlabel('t, с'); ylabel('x(t), м')
title(sprintf('Дальность x(t), \\alpha = %d°', alpha_deg))

% --- График высоты ---
figure('Color','w')
plot(t, y, 'LineWidth', 2); grid on; hold on;
yline(0, 'k--', 'LineWidth', 1.5); % Рисуем пунктирную линию "земли" (уровень 0)
ylim([-1, max(y) + 1]);            % Оставляем место снизу, чтобы увидеть прямую линию
xlabel('t, с'); ylabel('y(t), м')
title(sprintf('Высота y(t), \\alpha = %d°', alpha_deg))

% --- Траектория ---
figure('Color','w')
plot(x, y, 'LineWidth', 2); grid on; hold on;
yline(0, 'k-', 'LineWidth', 2);    % Рисуем сплошную линию "земли"
xlim([0, max(x) + 1]);             % Добавляем отступы по краям
ylim([-1, max(y) + 1]);            % Добавляем отступ снизу
xlabel('x, м'); ylabel('y, м')
title(sprintf('Траектория, \\alpha = %d°', alpha_deg))
axis equal;                        % Сохраняем равный масштаб осей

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