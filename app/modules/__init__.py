from app.modules.anisotropic.handlers import router as anisotropic_router
from app.modules.cann.handlers import router as cann_router
from app.modules.isotropic.handlers import router as isotropic_router
from app.modules.dic.handlers import router as dic_router

routers = [isotropic_router, anisotropic_router, cann_router, dic_router]
