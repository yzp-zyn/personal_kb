"""项目统一的异常类型。"""


class PersonalKBError(Exception):
    """个人知识库项目的基类异常。"""


class ConfigError(PersonalKBError):
    """配置缺失或不合法。"""


class GitHubError(PersonalKBError):
    """GitHub 抓取失败。"""


class ProviderError(PersonalKBError):
    """模型或向量服务调用失败。"""


class KnowledgeBaseError(PersonalKBError):
    """知识库文件、索引或检索相关错误。"""
