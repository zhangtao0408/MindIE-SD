def add_lib_preload(self, lib_type):
    """Enable TCMalloc/JeMalloc/intel OpenMP."""
    library_paths = []
    if "CONDA_PREFIX" in os.environ:
        library_paths.append(f"{os.environ['CONDA_PREFIX']}/lib")
    if "VIRTUAL_ENV" in os.environ:
        library_paths.append(f"{os.environ['VIRTUAL_ENV']}/lib")

    library_paths += [
        f"{expanduser('~')}/.local/lib",
        "/usr/local/lib",
        "/usr/local/lib64",
        "/usr/lib",
        "/usr/lib64",
    ]

    lib_find = False
    lib_set = False
    for item in os.getenv("LD_PRELOAD", "").split(":"):
        if item.endswith(f"lib{lib_type}.so"):
            lib_set = True
            break
    if not lib_set:
        for lib_path in library_paths:
            library_file = os.path.join(lib_path, f"lib{lib_type}.so")
            matches = glob.glob(library_file)
            if len(matches) > 0:
                ld_preloads = [f"{matches[0]}", os.getenv("LD_PRELOAD", "")]
                os.environ["LD_PRELOAD"] = os.pathsep.join(
                    [p.strip(os.pathsep) for p in ld_preloads if p]
                )
                lib_find = True
                break
    return lib_set or lib_find

def is_numactl_available(self):
    numactl_available = False
    try:
        cmd = ["numactl", "-C", "0", "-m", "0", "hostname"]
        r = subprocess.run(
            cmd,
            env=os.environ,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if r.returncode == 0:
            numactl_available = True
    except Exception:
        pass
    return numactl_available

def set_memory_allocator(
    self, enable_tcmalloc=True, enable_jemalloc=False, use_default_allocator=False
):
    """
    Enable TCMalloc/JeMalloc with LD_PRELOAD and set configuration for JeMalloc.

    By default, PTMalloc will be used for PyTorch, but TCMalloc and JeMalloc can get better
    memory reuse and reduce page fault to improve performance.
    """
    if enable_tcmalloc and enable_jemalloc:
        raise RuntimeError(
            "Unable to enable TCMalloc and JEMalloc at the same time."
        )

    if enable_tcmalloc:
        find_tc = self.add_lib_preload(lib_type="tcmalloc")
        if not find_tc:
            msg = f'{self.msg_lib_notfound} you can use "conda install -c conda-forge gperftools" to install {{0}}'
            logger.warning(msg.format("TCmalloc", "tcmalloc"))  # noqa: G001
        else:
            logger.info("Use TCMalloc memory allocator")

    elif enable_jemalloc:
        find_je = self.add_lib_preload(lib_type="jemalloc")
        if not find_je:
            msg = f'{self.msg_lib_notfound} you can use "conda install -c conda-forge jemalloc" to install {{0}}'
            logger.warning(msg.format("Jemalloc", "jemalloc"))  # noqa: G001
        else:
            logger.info("Use JeMalloc memory allocator")
            self.set_env(
                "MALLOC_CONF",
                "oversize_threshold:1,background_thread:true,metadata_thp:auto",
            )

    elif use_default_allocator:
        pass

    else:
        find_tc = self.add_lib_preload(lib_type="tcmalloc")
        if find_tc:
            logger.info("Use TCMalloc memory allocator")
            return
        find_je = self.add_lib_preload(lib_type="jemalloc")
        if find_je:
            logger.info("Use JeMalloc memory allocator")
            return
        logger.warning(
            """Neither TCMalloc nor JeMalloc is found in $CONDA_PREFIX/lib or $VIRTUAL_ENV/lib
                        or /.local/lib/ or /usr/local/lib/ or /usr/local/lib64/ or /usr/lib or /usr/lib64 or
                        %s/.local/lib/ so the LD_PRELOAD environment variable will not be set.
                        This may drop the performance""",
            expanduser("~"),
        )

def set_env(self, env_name, env_value):
    if not env_value:
        logger.warning("%s is None", env_name)
    if env_name not in os.environ:
        os.environ[env_name] = env_value
    elif os.environ[env_name] != env_value:
        logger.warning(
            "Overriding value with the one set in environment variable: %s. \
Value applied: %s. Value ignored: %s",
            env_name,
            os.environ[env_name],
            env_value,
        )

def set_multi_thread_and_allocator(
    self,
    ncores_per_instance,
    disable_iomp=False,
    set_kmp_affinity=True,
    enable_tcmalloc=True,
    enable_jemalloc=False,
    use_default_allocator=False,
):
    """
    Set multi-thread configuration and enable Intel openMP and TCMalloc/JeMalloc.

    By default, GNU openMP and PTMalloc are used in PyTorch. but Intel openMP and TCMalloc/JeMalloc are better alternatives
    to get performance benefit.
    """
    self.set_memory_allocator(
        enable_tcmalloc, enable_jemalloc, use_default_allocator
    )
    self.set_env("OMP_NUM_THREADS", str(ncores_per_instance))
    if not disable_iomp:
        find_iomp = self.add_lib_preload(lib_type="iomp5")
        if not find_iomp:
            msg = f'{self.msg_lib_notfound} you can use "conda install mkl" to install {{0}}'
            logger.warning(msg.format("iomp", "iomp5"))  # noqa: G001
        else:
            logger.info("Using Intel OpenMP")
            if set_kmp_affinity:
                self.set_env("KMP_AFFINITY", "granularity=fine,compact,1,0")
            self.set_env("KMP_BLOCKTIME", "1")