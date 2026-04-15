# -*- coding: utf-8 -*-
"""
MIT License

Copyright (c) 2026 XiaMin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, 
INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR 
A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR 
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, 
WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN 
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

简述
=============================================
版本: 1.0.1
作者: Faster Scoring Team XM
功能: 基于逻辑回归更快速的评分卡建模，适配风控专用场景
"""

from .general_utils import *
from .data_preproc import *
from .faster_binner import *
from .variable_filter import *
from .stepwise_train import *
from .model_scoring import *
from .model_visualize import *
from .score_report import *

__version__ = "1.0.1"   # 版本号
__author__ = "Faster Scoring Team XM"