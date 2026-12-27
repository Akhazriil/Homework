% --- Скрипт для запуска и отображения результатов Задания 7 ---

% 1. Имя вашего Simulink-файла (без расширения .slx)
modelName = 'seventh_lab'; % <--- ОБЯЗАТЕЛЬНО ЗАМЕНИТЕ!

% 2. Запуск симуляции
stopTime = 30; 
disp('Запуск модели...');
simOut = sim(modelName, 'StopTime', num2str(stopTime));
disp('Модель успешно отработала!');

% 3. Извлечение данных
t = simOut.tout; 
x1 = simOut.x1; x2 = simOut.x2;
u1 = simOut.u1; u2 = simOut.u2;

% =========================================================================
% ГРАФИК 1: Уровни воды в емкостях (x1 и x2 на одном графике)
% =========================================================================
figure('Name', 'Уровни воды', 'Color', 'w'); % Белый фон окна
hold on; grid on;

% Строим x1 (синяя сплошная) и x2 (красная штриховая)
plot(t, x1, 'b-', 'LineWidth', 2);
plot(t, x2, 'r--', 'LineWidth', 2);

% Добавляем вертикальные линии моментов возмущений
xline(10, 'k:', 'LineWidth', 1.5, 'Label', 'Q_1: 3 \rightarrow 2', ...
    'LabelOrientation', 'horizontal', 'LabelVerticalAlignment', 'bottom');
xline(20, 'k:', 'LineWidth', 1.5, 'Label', 'W_1: 2.25 \rightarrow 2.0', ...
    'LabelOrientation', 'horizontal', 'LabelVerticalAlignment', 'bottom');

title('Уровни воды в емкостях');
xlabel('Время (сек)');
ylabel('Уровень (м)');
legend('x_1 (Емкость 1)', 'x_2 (Емкость 2)', 'Location', 'best');
xlim([0 stopTime]);
ylim([1.8 2.4]); % Подбираем масштаб, чтобы были видны обе полки
hold off;

% =========================================================================
% ГРАФИК 2: Положение клапанов (u1 и u2 на одном графике)
% =========================================================================
figure('Name', 'Положение клапанов', 'Color', 'w');
hold on; grid on;

% Строим u1 (синяя сплошная) и u2 (красная штриховая)
plot(t, u1, 'b-', 'LineWidth', 2);
plot(t, u2, 'r--', 'LineWidth', 2);

% Отражаем события
xline(10, 'k:', 'LineWidth', 1.5);
xline(20, 'k:', 'LineWidth', 1.5);

% Отражаем ограничения Saturation (от 0 до 1)
yline(1, 'k-.', 'Верхний предел', 'LabelHorizontalAlignment', 'left');
yline(0, 'k-.', 'Нижний предел', 'LabelHorizontalAlignment', 'left');

title('Степень открытия клапанов (C_1 и C_2)');
xlabel('Время (сек)');
ylabel('Положение клапана (0...1)');
legend('u_1 (Клапан 1)', 'u_2 (Клапан 2)', 'Location', 'best');
xlim([0 stopTime]);
ylim([-0.1 1.1]);
hold off;

disp('Графики построены.');