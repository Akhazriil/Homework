modelName = 'seventh_lab';

% 2. Запуск симуляции
stopTime = 30;
disp('Запуск модели...');
simOut = sim(modelName, 'StopTime', num2str(stopTime));

% 3. Извлечение данных
t  = simOut.tout;
x1 = simOut.x1; x2 = simOut.x2;
u1 = simOut.u1; u2 = simOut.u2;

% 4. Построение обоих графиков в одном окне
figure('Name', 'Результаты моделирования', 'Color', 'b', ...
       'Position', [100 100 900 700]);

% --- Верхний график: уровни воды ---
subplot(2,1,1);
hold on; grid on;
plot(t, x1, 'b-',  'LineWidth', 2);
plot(t, x2, 'r--', 'LineWidth', 2);

xline(10, 'k:', 'LineWidth', 1.5, 'Label', 'Q_1: 3 \rightarrow 2', ...
    'LabelOrientation', 'horizontal', 'LabelVerticalAlignment', 'bottom');
xline(20, 'k:', 'LineWidth', 1.5, 'Label', 'W_1: 2.25 \rightarrow 2.0', ...
    'LabelOrientation', 'horizontal', 'LabelVerticalAlignment', 'bottom');

title('Уровни воды в емкостях');
xlabel('Время (сек)');
ylabel('Уровень (м)');
legend('x_1 (Емкость 1)', 'x_2 (Емкость 2)', 'Location', 'best');
xlim([0 stopTime]);
ylim([1.8 3]);
hold off;

% --- Нижний график: положение клапанов ---
subplot(2,1,2);
hold on; grid on;
plot(t, u1, 'b-',  'LineWidth', 2);
plot(t, u2, 'r--', 'LineWidth', 2);

xline(10, 'k:', 'LineWidth', 1.5);
xline(20, 'k:', 'LineWidth', 1.5);

yline(1, 'k-.', 'Верхний предел', 'LabelHorizontalAlignment', 'left');
yline(0, 'k-.', 'Нижний предел',  'LabelHorizontalAlignment', 'left');

title('Степень открытия клапанов (C_1 и C_2)');
xlabel('Время (сек)');
ylabel('Положение клапана (0...1)');
legend('u_1 (Клапан 1)', 'u_2 (Клапан 2)', 'Location', 'best');
xlim([0 stopTime]);
ylim([-0.1 1.1]);
hold off;

disp('Графики построены.');