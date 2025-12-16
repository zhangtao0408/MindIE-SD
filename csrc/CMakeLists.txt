cmake_minimum_required(VERSION 3.10)

# 合并项目：同时构建PTAExtensionOPS和share_memory两个模块
project(CSRC_EXTENSIONS)

# 公共配置部分
execute_process(
  COMMAND python3 -c "import site; print(site.getsitepackages()[0])"
  OUTPUT_VARIABLE python_site_packages_path
)
string(STRIP "${python_site_packages_path}" python_site_packages_path)

set(PYTHON_PATH ${python_site_packages_path})
set(PYTORCH_INSTALL_PATH ${python_site_packages_path}/torch)
set(PYTORCH_NPU_INSTALL_PATH ${python_site_packages_path}/torch_npu)

# 检查必要的环境变量
if (NOT DEFINED ENV{ASCEND_HOME_PATH})
    MESSAGE(FATAL_ERROR "Not defined ASCEND_HOME_PATH")
endif()

# 公共编译选项
set(CMAKE_SKIP_RPATH TRUE)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-conversion-null")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-deprecated-declarations")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pipe -fstack-protector-strong")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fpic -fpie -Wl,--build-id=none")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fexceptions")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-common")

set(CMAKE_CXX_FLAGS "-fstack-protector-all -Wl,-z,relro,-z,now,-z,noexecstack -fPIE -pie ${CMAKE_CXX_FLAGS}")
set(CMAKE_CXX_FLAGS "-fabi-version=11 ${CMAKE_CXX_FLAGS}")
set(CMAKE_CXX_FLAGS "-Wl,-Bsymbolic -rdynamic -Wl,--no-undefined ${CMAKE_CXX_FLAGS}")

# 公共链接选项
set(LD_FLAGS_GLOBAL "-shared -rdynamic -ldl -Wl,-z,relro \
    -Wl,-z,now -Wl,-z,noexecstack -Wl,--build-id=none -s")
set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} ${LD_FLAGS_GLOBAL} -fexceptions")
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} ${LD_FLAGS_GLOBAL} \
    -pie -fPIE")

# ABI版本控制
if(DEFINED ENV{USER_ABI_VERSION})
    string(STRIP "$ENV{USER_ABI_VERSION}" ABI)
    if(NOT (ABI STREQUAL "0" OR ABI STREQUAL "1"))
        message(FATAL_ERROR "The value of USER_ABI_VERSION must be 0 or 1, but current value is '${ABI}'")
    endif()
else()
    set(ABI 0)
endif()

if(NOT "$ENV{ASCEND_CUSTOM_PATH}" STREQUAL "")
    set(ASCEND_PATH $ENV{ASCEND_CUSTOM_PATH})
else()
    set(ASCEND_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
set(ACL_INCLUDE_DIRS ${ASCEND_PATH}/include)
include_directories(
  ${ACL_INCLUDE_DIRS}
  ${ACL_INCLUDE_DIRS}/aclnn
  )

# 公共包含目录
include_directories(
    ${PYTHON_PATH}/torch/include/torch/csrc/api/include
    ${PYTHON_PATH}/torch/include
    $ENV{ASCEND_HOME_PATH}/include/
    ${PYTHON_PATH}/torch_npu/include/
    ./
    ${PYTORCH_INSTALL_PATH}/include
    ${PYTORCH_INSTALL_PATH}/include/torch/csrc/api/include
    ${PYTORCH_INSTALL_PATH}/include/torch/csrc/distributed
    ${PYTORCH_NPU_INSTALL_PATH}/include
    ${PYTORCH_NPU_INSTALL_PATH}/include/third_party/acl/inc
    ${PYTORCH_NPU_INSTALL_PATH}/include/third_party/hccl/inc
)

# 公共链接目录
link_directories(
    ${PYTORCH_INSTALL_PATH}/lib
    ${PYTORCH_NPU_INSTALL_PATH}/lib
    $ENV{ASCEND_HOME_PATH}/lib64/
    ${PYTHON_PATH}/torch/lib/
    ${PYTHON_PATH}/torch_npu/lib/
)

# 调试和发布配置
set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall")
set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall")

# 项目1: PTAExtensionOPS - 算子扩展库
add_library(PTAExtensionOPS SHARED
    ./plugin/register_ops.cpp
    ./plugin/rope.cpp
    ./plugin/la.cpp
    ./plugin/matmulv2.cpp
    ./plugin/batchmatmulv3.cpp
    ./plugin/batchmatmulv2.cpp
    ./plugin/batchmatmulv3duo.cpp
    ./plugin/adalayernorm.cpp
    ./plugin/find_op_path.cpp
    ./plugin/la_preprocess.cpp
    ./plugin/rainfusionattention.cpp)

target_compile_features(PTAExtensionOPS PRIVATE cxx_std_17)
target_compile_options(PTAExtensionOPS PRIVATE -D_GLIBCXX_USE_CXX11_ABI=${ABI})

include_directories(${PYTORCH_NPU_INSTALL_PATH}/include/third_party/acl/inc)
include_directories(${PYTORCH_NPU_INSTALL_PATH}/include/third_party/hccl/inc)
include_directories(${PYTORCH_NPU_INSTALL_PATH}/include)
include_directories(${PYTORCH_INSTALL_PATH}/include)
include_directories(${PYTORCH_INSTALL_PATH}/include/torch/csrc/distributed)
include_directories(${PYTORCH_INSTALL_PATH}/include/torch/csrc/api/include)

execute_process(
  COMMAND which python3
  OUTPUT_VARIABLE Python3_EXECUTABLE
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
execute_process(
  COMMAND ${Python3_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_path('include'))"
  OUTPUT_VARIABLE Python3_INCLUDE_DIRS
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
execute_process(
  COMMAND ${Python3_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))"
  OUTPUT_VARIABLE Python3_LIBRARY_DIRS
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
execute_process(
  COMMAND ${Python3_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_config_var('LDLIBRARY'))"
  OUTPUT_VARIABLE Python3_LIBRARY_NAME
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
set(Python3_LIBRARIES ${Python3_LIBRARY_DIRS}/${Python3_LIBRARY_NAME})
if(NOT EXISTS "${Python3_LIBRARIES}")
    message(STATUS "Python library ${Python3_LIBRARIES} not found, trying alternate suffix...")
    string(REGEX MATCH "(\\.[^.]+)$" PYLIB_NAME_EXT "${Python3_LIBRARY_NAME}")
    string(REGEX REPLACE "(\\.[^.]+)$" "" PYLIB_NAME_WE "${Python3_LIBRARY_NAME}")
    
    if(PYLIB_NAME_EXT STREQUAL ".so")
        set(Python3_LIBRARIES "${Python3_LIBRARY_DIRS}/${PYLIB_NAME_WE}.a")
    elseif(PYLIB_NAME_EXT STREQUAL ".a")
        set(Python3_LIBRARIES "${Python3_LIBRARY_DIRS}/${PYLIB_NAME_WE}.so")
    else()
        message(FATAL_ERROR "Unknown Python library extension: ${Python3_LIBRARY_NAME}")
    endif()

    if(NOT EXISTS "${Python3_LIBRARIES}")
        message(FATAL_ERROR "Python library not found after checking .so and .a: ${Python3_LIBRARIES}")
    else()
        message(STATUS "Found alternate Python library: ${Python3_LIBRARIES}")
    endif()
else()
    message(STATUS "Found Python library: ${Python3_LIBRARIES}")
endif()
include_directories(${Python3_INCLUDE_DIRS})  
link_directories(${Python3_LIBRARY_DIRS})   

target_link_libraries(PTAExtensionOPS PUBLIC 
  c10 
  torch 
  torch_cpu 
  torch_npu 
  ascendcl 
  ${Python3_LIBRARIES}
  ${ASCEND_PATH}/lib64/libascendcl.so
  ${ASCEND_PATH}/lib64/libnnopbase.so
  ${ASCEND_PATH}/lib64/libopapi.so
  )
target_link_libraries(PTAExtensionOPS PUBLIC c10 torch torch_cpu torch_npu ascendcl)

# 项目2: share_memory - 共享内存Python扩展
find_package(PythonInterp REQUIRED)
set(pybind11_DIR ${PYTHON_PATH}/pybind11/share/cmake/pybind11)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(share_memory ./share_memory/share_memory.cpp)
target_compile_options(share_memory PRIVATE -D_GLIBCXX_USE_CXX11_ABI=${ABI})
target_compile_features(share_memory PRIVATE cxx_std_17)
target_link_libraries(share_memory PRIVATE
    ascendcl stdc++ c10 torch_cpu torch_python torch_npu ${PYTHON_LIBRARIES}
)
