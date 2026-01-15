# Mini-ViT

Реализация миниатюрной версии Vision Transformer (ViT) для классификации изображений CIFAR-10 c обучением на CPU.

## Содержание
- [Архитектура Vision Transformer](#архитектура-vision-transformer)
- [Позиционные энкодеры](#позиционные-энкодеры)
- [TensorBoard логирование](#tensorboard-логирование)
- [Требования](#требования)
- [Параметры конфигурации](#параметры-конфигурации)
- [Результаты](#результаты)

## Архитектура Vision Transformer

![vit_figure](./pics/vit_figure.png)
![confidence-and-attention-of-vision-transformers-vit](./pics/confidence-and-attention-of-vision-transformers-vit.jpg)

### Основные компоненты:

#### 1. **Patch Embedding**
Изображение 32×32 разбивается на 8×8 патчей (всего 16 патчей):
```
Вход: [batch, 3, 32, 32]
Выход: [batch, 16, 256]
```

#### 2. **CLS Token**
Специальный токен классификации, который собирает информацию о всем изображении:
```python
self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
```

#### 3. **Positional Encoding**
Позиционные эмбеддинги добавляют информацию о расположении патчей.

#### 4. **Transformer Encoder**
Состоит из 5 блоков, каждый содержит:
- **Multi-Head Self-Attention** (8 голов)
- **Layer Normalization**
- **MLP** (коэффициент расширения 4)
- **Residual Connections**

#### 5. **Classification Head**
Линейный слой для классификации по 10 классам CIFAR-10.

## Позиционные энкодеры

### 1. **Обучаемые 1D позиционные энкодеры**
```python
# Инициализация случайными значениями
self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim))
```
**Преимущества:**
- Простота реализации
- Может адаптироваться к данным
- Стандартный подход в оригинальном ViT

**Недостатки:**
- Не обобщается на последовательности длиннее, чем видел при обучении
- Требует дополнительных параметров

### 2. **Синусоидальные (фиксированные) энкодеры**
Формула из оригинальной статьи "Attention Is All You Need":
```python
PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

**Реализация:**
```python
def _create_sinusoidal_pos_embed(self):
    positions = torch.arange(0, num_positions).float().unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, embed_dim, 2).float() * 
        -(math.log(10000.0) / embed_dim)
    )
    
    pos_embed = torch.zeros(num_positions, embed_dim)
    pos_embed[:, 0::2] = torch.sin(positions * div_term)
    pos_embed[:, 1::2] = torch.cos(positions * div_term)
    
    return pos_embed.unsqueeze(0)
```

**Преимущества:**
- Фиксированные, не требуют обучения
- Обобщаются на последовательности любой длины
- Кодируют относительные позиции
- Меньше параметров модели

**Недостатки:**
- Не адаптируются к данным
- Менее гибкие

### 3. **2D позиционные энкодеры**
Для изображений имеет смысл использовать 2D энкодеры, которые учитывают структуру сетки:

**Формула для 2D:**
```python
# Для x координат:
PE_x(pos_x, 2i) = sin(pos_x / 10000^(4i/d_model))
PE_x(pos_x, 2i+1) = cos(pos_x / 10000^(4i/d_model))

# Для y координат:
PE_y(pos_y, 2i) = sin(pos_y / 10000^(4i/d_model))
PE_y(pos_y, 2i+1) = cos(pos_y / 10000^(4i/d_model))
```

**Реализация:**
```python
def _create_2d_sinusoidal_embed(self):
    # Создаем координатную сетку
    y_pos = torch.arange(grid_size).float()
    x_pos = torch.arange(grid_size).float()
    
    # Нормализуем
    y_pos = y_pos / grid_size
    x_pos = x_pos / grid_size
    
    # Применяем синусоиды отдельно для x и y
    # ... аналогично 1D, но для каждой координаты
```

**Преимущества:**
- Учитывает 2D структуру изображений
- Более естественно для компьютерного зрения

**Недостатки:**
- Более сложная реализация


## TensorBoard логирование

### 1. **Основные метрики**
| Метрика | Описание | Где смотреть |
|---------|----------|--------------|
| **Loss/Train** | Функция потерь на обучении | SCALARS |
| **Loss/Validation** | Функция потерь на валидации | SCALARS |
| **Accuracy/Train** | Точность на обучении (%) | SCALARS |
| **Accuracy/Validation** | Точность на валидации (%) | SCALARS |
| **Learning_Rate** | Изменение learning rate | SCALARS |

### 2. **Confusion Matrices**
| Матрица | Описание | Частота обновления |
|---------|----------|-------------------|
| **Confusion_Matrix/Train** | Матрица ошибок на обучении | Каждая эпоха |
| **Confusion_Matrix/Validation** | Матрица ошибок на валидации | Каждая эпоха |
| **Confusion_Matrix/Train_Normalized** | Нормализованная матрица (тренировка) | Каждая эпоха |
| **Confusion_Matrix/Validation_Normalized** | Нормализованная матрица (валидация) | Каждая эпоха |

### 3. **Визуализация внимания**
| Компонент | Описание | Что показывает |
|-----------|----------|----------------|
| **Attention/Block_1** | Attention heatmap из первого трансформерного блока | Как модель видит изображение на раннем этапе |
| **Attention/Block_5** | Attention heatmap из последнего блока | Финальное внимание перед классификацией |
| **Attention Overlay** | Наложение attention на изображение | На какие области смотрит модель |

### 4. **Графики и распределения**
| Элемент | Описание |
|---------|----------|
| **Training_Curves** | Графики loss и accuracy за все эпохи |
| **Weights и Gradients** | Распределения весов и градиентов |
| **Predictions/Probabilities** | Распределение вероятностей предсказаний |

## Requiremnts

```txt
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24.0
tqdm>=4.65.0
matplotlib>=3.7.0
seaborn>=0.12.0
tensorboard>=2.13.0
scikit-learn>=1.3.0
```



## Параметры конфигурации
Основные гиперпараметры в коде:
```python
config3 = {
    'img_size': 32,
    'patch_size': 8,
    'in_channels': 3,
    'num_classes': 10,
    'embed_dim': 256,
    'depth': 5,
    'num_heads': 8,
    'mlp_ratio': 4,
    'dropout': 0.1,
    'batch_size': 64,
    'epochs': 10,
    'lr': 3e-4,
    'weight_decay': 1e-4,
    'patch_emb_class': "PatchEmbedding",
    'debug': True
}
```

### Multi-Head Self-Attention
```python
# Форма тензоров:
# Q, K, V: [batch, num_heads, seq_len, head_dim]
# Attention: [batch, num_heads, seq_len, seq_len]
```

### Patch Embedding
```python
# Разбивка изображения на патчи
x = x.unfold(2, patch_size, patch_size)
     .unfold(3, patch_size, patch_size)
# Результат: [batch, num_patches, patch_dim]
```

### Отладка внимания
```python
# Проверка нормировки softmax
sum_probs = attn_probs.sum(dim=-1)
max_diff = torch.abs(sum_probs - 1.0).max()
# Условие: max_diff < 1e-4
```


## Визуализации в TensorBoard

### 1. **Attention Heatmaps**
```
Первый блок (Block 1):
  - Более рассеянное внимание
  - Фокус на низкоуровневых признаках

Последний блок (Block 6):
  - Сфокусированное внимание
  - Выделение семантически важных областей
```

### 2. **Confusion Matrix Analysis**
```
Хорошая модель:
  - Высокие значения на диагонали
  - Низкие значения вне диагонали
  
Проблемные классы:
  - cat/dog (похожие классы)
  - automobile/truck (сходные транспортные средства)
```

## Результаты

![heatmap_cat](./pics/heatmap_cat.png)

![conf_matr](./pics/conf_matr.png)

