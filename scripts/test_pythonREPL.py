import matplotlib.pyplot as plt
from io import BytesIO
import base64
from langchain.agents import Tool
from langchain_core.tools import tool
from langchain_experimental.tools import PythonREPLTool
from typing import Optional, Dict, Any

class EnhancedPythonREPL(PythonREPLTool):
    """增强的Python REPL工具，支持捕获Matplotlib图像"""
    
    def __init__(self):
        super().__init__()
        self.counter = 0
        plt.switch_backend('Agg')  # 强制使用非交互模式

    def _capture_figures(self) -> Dict[str, str]:
        """捕获所有当前Matplotlib图形并转为base64"""
        images = {}
        while plt.get_fignums():
            fig = plt.gcf()
            buf = BytesIO()
            
            # 保存为高分辨率图像
            fig.savefig(
                buf, 
                format='png', 
                bbox_inches='tight', 
                dpi=150,  # 调整分辨率
                transparent=True  # 支持透明背景
            )
            
            # 生成唯一文件名
            filename = f"figure_{self.counter}.png"
            images[filename] = base64.b64encode(buf.getvalue()).decode('utf-8')
            
            plt.close(fig)  # 清理图形
            self.counter += 1
            buf.close()
        return images

    def _run(
        self, 
        code: str, 
        timeout: Optional[int] = 30,  # 增加执行超时时间
        **kwargs: Any
    ) -> Dict[str, Any]:
        """执行代码并返回结构化结果"""
        try:
            # 执行原始Python代码
            text_output = super()._run(code)
            
            # 捕获生成的图像
            image_data = self._capture_figures()
            
            return {
                "status": "success",
                "text": text_output,
                "images": image_data,
                "error": None
            }
        except Exception as e:
            return {
                "status": "error",
                "text": None,
                "images": {},
                "error": str(e)
            }

# 创建增强工具实例
repl_tool = EnhancedPythonREPL()

# 包装为LangChain标准工具
visualization_tool = Tool(
    name="Python_REPL_Visualization",
    description="执行Python代码并返回文本和图像。支持Matplotlib绘图。",
    func=repl_tool._run,
)

# 示例使用方式
if __name__ == "__main__":
    # 测试绘图代码
    test_code = """
import numpy as np
x = np.linspace(0, 10, 100)
y = np.sin(x)
plt.figure()
plt.plot(x, y)
plt.title('Sine Wave')
plt.xlabel('X')
plt.ylabel('Y')
    """
    
    # 执行测试
    result = visualization_tool.run(test_code)
    
    # 解析结果
    if result["status"] == "success":
        print("文本输出:", result["text"])
        
        # 生成Markdown格式的图像展示
        for filename, b64_img in result["images"].items():
            print(f"\n![{filename}](data:image/png;base64,{b64_img})")
    else:
        print("执行错误:", result["error"])