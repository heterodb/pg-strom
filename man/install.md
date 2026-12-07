@ja:#インストール
@en:#Installation

@ja{
本章ではPG-Stromのインストール手順について説明します。
}
@en{
This chapter introduces the steps to install PG-Strom.
}

@ja:##チェックリスト
@en:##Checklist

@ja{
- **ハードウェア**
    - CUDA ToolkitのサポートするLinuxオペレーティングシステムを動作可能な x86_64 アーキテクチャのハードウェアが必要です。 
    - CPU、ストレージ、およびネットワークデバイスには特別な要件はありませんが、[note002:HW Validation List](https://github.com/heterodb/pg-strom/wiki/002:-HW-Validation-List)はハードウェア選定の上で参考になるかもしれません。
    - GPUダイレクトSQL実行を利用するにはNVME規格に対応したSSD、またはRoCEに対応した高速NICが必要で、GPUと同一のPCIe Root Complex配下に接続されている必要があります。
- **GPUデバイス**
    - PG-Stromを実行するには少なくとも一個のGPUデバイスがシステム上に必要です。これらはCUDA Toolkitでサポートされており、computing capability が7.5以降のモデル（Turing世代以降）である必要があります。
    - [002: HW Validation List - List of supported GPU models](https://github.com/heterodb/pg-strom/wiki/002:-HW-Validation-List#list-of-supported-gpu-models)を参考にGPUを選定してください。
- **Operating System**
    - PG-Stromの実行には、CUDA Toolkitによりサポートされているx86_64アーキテクチャ向けのLinux OSが必要です。推奨環境はRed Hat Enterprise LinuxまたはRocky Linuxバージョン 10.x、9.x、または8.xです。
    - GPUダイレクトSQL（cuFileドライバ）を利用するには、CUDA Toolkitに含まれるnvidia-fsドライバと、Mellanox OFED (OpenFabrics Enterprise Distribution) ドライバのインストールが必要です。
- **PostgreSQL**
    - PG-Strom v6.1の実行にはPostgreSQLバージョン15以降が必要です。
    - PG-Stromが内部的に利用しているAPIの中には、これ以前のバージョンでは提供されていないものが含まれています。
- **CUDA Toolkit**
    - PG-Stromの実行にはCUDA Toolkit バージョン13.0以降が必要です。
    - PG-Stromが内部的に利用しているAPIの中には、これ以前のバージョンでは提供されていないものが含まれています。
}
@en{
- **Server Hardware**
    - It requires generic x86_64 hardware that can run Linux operating system supported by CUDA Toolkit. We have no special requirement for CPU, storage and network devices.
    - [note002:HW Validation List](https://github.com/heterodb/pg-strom/wiki/002:-HW-Validation-List) may help you to choose the hardware.
    - GPU Direct SQL Execution needs NVME-SSD devices, or fast network card with RoCE support, and to be installed under the same PCIe Root Complex where GPU is located on.
- **GPU Device**
    - PG-Strom requires at least one GPU device on the system, which is supported by CUDA Toolkit, has computing capability 7.5 (Turing generation) or later;
    - Please check at [002: HW Validation List - List of supported GPU models](https://github.com/heterodb/pg-strom/wiki/002:-HW-Validation-List#list-of-supported-gpu-models) for GPU selection.
- **Operating System**
    - PG-Strom requires Linux operating system for x86_64 architecture, and its distribution supported by CUDA Toolkit. Our recommendation is Red Hat Enterprise Linux or Rocky Linux version 10.x, 9.x or 8.x series.
    - GPU Direct SQL (with cuFile driver) needs the `nvidia-fs` driver distributed with CUDA Toolkit, and Mellanox OFED (OpenFabrics Enterprise Distribution) driver.
- **PostgreSQL**
    - PG-Strom v6.1 requires PostgreSQL v15 or later.
    - Some of PostgreSQL APIs used by PG-Strom internally are not included in the former versions.
- **CUDA Toolkit**
    - PG-Strom requires CUDA Toolkit version 12.2update1 or later.
    - Some of CUDA Driver APIs used by PG-Strom internally are not included in the former versions.
}

@ja:##インストール手順
@en:##Steps to Install

@ja{
一連のインストール手順は以下の通りとなります。

1. H/Wの初期設定
1. OSのインストール
1. MOFEDドライバのインストール
1. CUDA Toolkit のインストール
1. HeteroDB拡張モジュールのインストール
1. PostgreSQLのインストール
1. PG-Stromのインストール
1. PostgreSQL拡張モジュールのインストール（必要に応じて）
    - PostGIS
    - contrib/cube
}
@en{
The overall steps to install are below:

1. Hardware Configuration
1. OS Installation
1. MOFED Driver installation
1. CUDA Toolkit installation
1. HeteroDB Extra Module installation
1. PostgreSQL installation
1. PG-Strom installation
1. PostgreSQL Extensions installation
    - PostGIS
    - contrib/cube
}

@ja:## OSのインストール
@en:## OS Installation

@ja{
CUDA ToolkitのサポートするLinuxディストリビューションを選択し、個々のディストリビューションのインストールプロセスに従ってインストール作業を行ってください。 CUDA ToolkitのサポートするLinuxディストリビューションは、[NVIDIA DEVELOPER ZONE](https://developer.nvidia.com/)において紹介されています。
}
@en{
Choose a Linux distribution which is supported by CUDA Toolkit, then install the system according to the installation process of the distribution. [NVIDIA DEVELOPER ZONE](https://developer.nvidia.com/) introduces the list of Linux distributions which are supported by CUDA Toolkit.
}
@ja{
Red Hat Enterprise Linux 8.x系列（Rocky Linux 8.x系列を含む）の場合、ソフトウェア構成は、ベース環境として「最小限のインストール」を選択し、さらに追加のソフトウェアとして「開発ツール」を選択してください。

Red Hat Enterprise Linux 9.x系列（Rocky Linux 9.x系列を含む）の場合、ソフトウェア構成は、ベース環境として「最小限のインストール」を選択し、さらに追加のソフトウェアとして「標準」「開発ツール」を選択してください。

Red Hat Enterprise Linux 10.x系列（Rocky Linux 10.x系列を含む）の場合、ソフトウェア構成は、ベース環境として「最小限のインストール」を選択し、さらに追加のソフトウェアとして「標準」「開発ツール」を選択してください。
}
@en{
In case of Red Hat Enterprise Linux 8.x series (including Rocky Linux 8.x series), choose "Minimal installation" as base environment, and also check the "Development Tools" add-ons for the software selection

In case of Red Hat Enterprise Linux 9.x series (including Rocky Linux 9.x series), choose "Minimal installation" as base environment, and also check the "Standard" and "Development Tools" add-ons for the software selection

In case of Red Hat Enterprise Linux 10.x series (including Rocky Linux 10.x series), choose "Minimal installation" as base environment, and also check the "Standard" and "Development Tools" add-ons for the software selection
}

![RHEL10 Software Selection](./img/rhel10_package_selection.png)

@ja{
サーバーへのOSインストール後、サードパーティーのパッケージをインストールするために、パッケージリポジトリの設定を行います。

なお、インストーラで「開発ツール」を選択しなかった場合、以下のコマンドでOSインストール後に追加インストールする事が可能です。
}
@en{
Next to the OS installation on the server, go on the package repository configuration to install the third-party packages.

If you didn't check the "Development Tools" at the installer, we can additionally install the software using the command below after the operating system installation.
}

```
# dnf groupinstall 'Development Tools'
```

@ja{
!!! Tip
    サーバに搭載されているGPUが新しすぎる場合、OS起動中にクラッシュ等の問題が発生する場合があります。
    その場合、カーネル起動オプションに`nouveau.modeset=0`を追加して標準のグラフィックスドライバを無効化する事で
    問題を回避できるかもしれません。
}
@en{
!!! Tip
    If GPU devices installed on the server are too new, it may cause system crash during system boot.
    In this case, you may avoid the problem by adding `nouveau.modeset=0` onto the kernel boot option, to disable
    the inbox graphic driver.
}

@ja:### IOMMUの無効化
@en:### Disables IOMMU

@ja{
GPU-Direct SQLはCUDAのGPUDirect Storage (cuFile)というAPIを使用しています。

GPUDirect Storageの利用に先立って、OS側でIOMMUの設定を無効化する必要があります。

[NVIDIA GPUDirect Storage Installation and Troubleshooting Guide](https://docs.nvidia.com/gpudirect-storage/troubleshooting-guide/index.html#install-prereqs)の記述を参考に、カーネル起動オプションの設定を行ってください。
}
@en{
GPU-Direct SQL uses GPUDirect Storage (cuFile) API of CUDA.

Prior to using GPUDirect Storage, it needs to disable the IOMMU configuration on the OS side.

Configure the kernel boot option according to the [NVIDIA GPUDirect Storage Installation and Troubleshooting Guide](https://docs.nvidia.com/gpudirect-storage/troubleshooting-guide/index.html#install-prereqs) description.
}

@ja{
IOMMUを無効化するには、カーネル起動オプションに`amd_iommu=off` (AMD製CPUの場合)または、`intel_iommu=off` (Intel製CPUの場合)の設定を付加します。
}
@en{
To disable IOMMU, add `amd_iommu=off` (for AMD CPU) or `intel_iommu=off` (for Intel CPU) to the kernel boot options.
}
@ja:#### RHEL9/RHEL10における設定
@en:#### Configuration at RHEL9/RHEL10

@ja{
以下のコマンドを実行し、カーネル起動オプションを追加してください。
}
@en{
The command below adds the kernel boot option.
}

```
# grubby --update-kernel=ALL --args="amd_iommu=off"
```

@ja:#### RHEL8における設定
@en:#### Configuration at RHEL8
@ja{
エディタで`/etc/default/grub`を編集し、`GRUB_CMDLINE_LINUX_DEFAULT=`行に上記のオプションを付加してください。

例えば、以下のような設定となるはずです。
}
@en{
Open `/etc/default/grub` with an editor and add the above option to the `GRUB_CMDLINE_LINUX_DEFAULT=` line.

For example, the settings should look like this:
}
```
  :
GRUB_CMDLINE_LINUX="rhgb quiet amd_iommu=off"
  :
```
@ja{
以下のコマンドを実行し、この設定をカーネル起動オプションに反映します。
}
@en{
Run the following commands to apply the configuration to the kernel bool options.
}
```
-- for BIOS based system
# grub2-mkconfig -o /boot/grub2/grub.cfg
# shutdown -r now

-- for UEFI based system
# grub2-mkconfig -o /boot/efi/EFI/redhat/grub.cfg
# shutdown -r now
```

@ja:### nouveauドライバの無効化
@en:### Disables nouveau driver

@ja{
NVIDIA製GPU向けオープンソースの互換ドライバであるnouveauドライバがロードされている場合、nvidiaドライバをロードする事ができません。
この場合は、nouveauドライバの無効化設定を行った上でシステムを一度再起動してください。

nouveauドライバを無効化するには、以下の設定を`/etc/modprobe.d/disable-nouveau.conf`という名前で保存し、`dracut`コマンドを実行してLinux kernelのブートイメージに反映します。
その後、システムを一度再起動してください。
}
@en{
When the nouveau driver, that is an open source compatible driver for NVIDIA GPUs, is loaded, it prevent to load the nvidia driver.
In this case, reboot the operating system after a configuration to disable the nouveau driver.

To disable the nouveau driver, put the following configuration onto `/etc/modprobe.d/disable-nouveau.conf`, and run `dracut` command to apply them on the boot image of Linux kernel.
Then, restart the system once.
}
```
# cat > /etc/modprobe.d/disable-nouveau.conf <<EOF
blacklist nouveau
options nouveau modeset=0
EOF
# dracut -f
# shutdown -r now
```

@ja{
!!! Tip
    `dracut -f`は、現在動作中のLinux kernelのブートイメージのみを再生成します。
    `dnf update`等で新しいLinux kernelをインストールした直後で、再起動後に新しいカーネルで起動する場合は、
    以下のように`--regenerate-all`オプションを付けて、インストール済みの全てのカーネルのブートイメージを再生成してください。
}
@en{
!!! Tip
    `dracut -f` regenerates only the boot image of the currently running Linux kernel.
    If you have just installed a newer Linux kernel (e.g., by `dnf update`) and the system will boot with it after the restart,
    add the `--regenerate-all` option as follows, to regenerate the boot images of all the installed kernels.
}
```
# dracut -f --regenerate-all
```

@ja:### 追加リポジトリの有効化
@en:### Enables extra repositories

#### EPEL(Extra Packages for Enterprise Linux)
@ja{
PG-Stromの実行に必要なソフトウェアモジュールのいくつかは、EPEL(Extra Packages for Enterprise Linux)の一部として配布されています。
これらのソフトウェアを入手するためにEPELパッケージ群のリポジトリ定義をyumシステムに追加する必要があります。
}
@en{
Several software modules required by PG-Strom are distributed as a part of EPEL (Extra Packages for Enterprise Linux).
You need to add a repository definition of EPEL packages for yum system to obtain these software.
}
@ja{
EPELリポジトリから入手するパッケージの一つがDKMS(Dynamic Kernel Module Support)です。これは動作中のLinuxカーネルに適合したLinuxカーネルモジュールをオンデマンドでビルドするためのフレームワークで、NVIDIAのGPUデバイスドライバなど関連するカーネルモジュールが使用しています。
Linuxカーネルモジュールは、Linuxカーネルのバージョンアップに追従して再ビルドが必要であるため、DKMSなしでのシステム運用は現実的ではありません。
}
@en{
One of the package we will get from EPEL repository is DKMS (Dynamic Kernel Module Support). It is a framework to build Linux kernel module for the running Linux kernel on demand; used for NVIDIA's GPU driver and related.
Linux kernel module must be rebuilt according to version-up of Linux kernel, so we don't recommend to operate the system without DKMS.
}
@ja{
EPELリポジトリの定義は `epel-release` パッケージにより提供され、[Fedora Project](https://docs.fedoraproject.org/en-US/epel/#_quickstart)のサイトから入手する事ができます。
}
@en{
`epel-release` package provides the repository definition of EPEL. You can obtain the package from the [Fedora Project](https://docs.fedoraproject.org/en-US/epel/#_quickstart) website.
}

```
-- For RHEL10
# dnf install https://dl.fedoraproject.org/pub/epel/epel-release-latest-10.noarch.rpm

-- For RHEL9
# dnf install https://dl.fedoraproject.org/pub/epel/epel-release-latest-9.noarch.rpm

-- For RHEL8
# dnf install https://dl.fedoraproject.org/pub/epel/epel-release-latest-8.noarch.rpm

-- For Rocky8/Rocky9
# dnf install epel-release
```
#### Red Hat CodeReady Linux Builder
@ja{
MOFED（Mellanox OpenFabrics Enterprise Distribution）ドライバのインストールには、Red Hat Enterprise Linux 8.xの標準インストール構成では無効化されている Red Hat CodeReady Linux Builder リポジトリを有効化する必要があります。Rokey Linuxにおいては、このリポジトリは PowerTools と呼ばれています。

このリポジトリを有効化するには、以下のコマンドを実行します。
}
@en{
Installation of MOFED (Mellanox OpenFabrics Enterprise Distribution) driver requires the ***Red Hat CodeReady Linux Builder*** repository which is disabled in the default configuration of Red Hat Enterprise Linux 8.x installation. In Rocky Linux, it is called ***PowerTools***

To enable this repository, run the command below:
}

```
-- For RHEL10
# subscription-manager repos --enable codeready-builder-for-rhel-10-x86_64-rpms

-- For RHEL9
# subscription-manager repos --enable codeready-builder-for-rhel-9-x86_64-rpms

-- For Rocky9/Rocky10
# dnf config-manager --set-enabled crb

-- For RHEL8
# subscription-manager repos --enable codeready-builder-for-rhel-8-x86_64-rpms

-- For Rocky8
# dnf config-manager --set-enabled powertools
```

@ja:##DOCA(OFED)ドライバのインストール
@en:##DOCA(OFED) Driver Installation

@ja{
NVME-SSDからの直接データ読み出し（GPU-Direct SQL）を使用するには、DOCA(OFED)モジュールに含まれるnvmeドライバによって、OS標準のINBOXドライバを置き換える必要があります。
本節では、DOCA(OFED)モジュールの導入方法を説明します。

!!! Info
    なお、DOCA(OFED)モジュールのうちLinux kernel driver部分はかつてMOFED (Mellanox Open Fabric Enterprise Driver)と呼ばれ、現在でも
    [こちら](https://network.nvidia.com/products/infiniband-drivers/linux/mlnx_ofed/)からダウンロードする事ができます。
    しかし、既に長期保守（Long Term Support）のモードに入っており、RHEL10など新しい環境へドライバが提供される見通しがないため、
    PG-Stromのインストール手順としてはDOCA(OFED)パッケージの利用を推奨します。

なお、DOCA(OFED)モジュールの公式インストール手順は[こちら](https://docs.nvidia.com/dgx/dgx-rhel8-install-guide/installing-dofed-steps.html)となります。
}
@en{
To use direct data from NVME-SSD to GPU (GPU-Direct SQL), you need to replace the operating system default inbox driver with the NVME drive distributed by DOCA (OFED) module.
This section introduces the steps to install the DOCA (OFED) module.

!!! Info
   Note that the Linux kernel driver portion of the DOCA (OFED) module was formerly called MOFED (Mellanox Open Fabric Enterprise Driver),
   and can still be downloaded from [here](https://network.nvidia.com/products/infiniband-drivers/linux/mlnx_ofed/). 
   However, it has already entered Long Term Support mode, and there is no prospect of the driver being provided for newer environments
   such as RHEL10. So, we recommend using the DOCA (OFED) package for the PG-Strom installation procedure.

The official installation instructions for the DOCA (OFED) module can be found [here](https://docs.nvidia.com/dgx/dgx-rhel8-install-guide/installing-dofed-steps.html).
}

@ja:***リポジトリ定義の追加***
@en:***Add repository definition***

@ja{
以下のようにDOCAのリポジトリ定義を追加します。
RHEL10の場合、x86_64向けのパッケージはマイナーバージョンを含まない`rhel10`ディレクトリで配布されているため、`${releasever_major}`マクロを使用します。
（`rhel10.2`などマイナーバージョン付きのディレクトリはDPU(arm64)向けのみで、`${releasever_minor}`を付加するとリポジトリが見つからずエラーになります。）
RHEL8/9系列の場合、`${releasever_major}`マクロが使用できないため、OSのバージョンを直接記入します。
}
@en{
Add the DOCA repository definition as follows.
For RHEL10, x86_64 packages are distributed under the `rhel10` directory without minor version, so use the `${releasever_major}` macro.
(Directories with minor version such as `rhel10.2` are only for DPU (arm64); if you append `${releasever_minor}`, the repository will not be found.)
For RHEL 8/9 series, the `${releasever_major}` macro is not defined, so write the OS version directly.
}
@ja:RHEL10の場合の設定例
@en:Example configuration for RHEL10
```
# cat > /etc/yum.repos.d/doca.repo <<EOF
[doca]
name=DOCA Online Repo
baseurl=https://linux.mellanox.com/public/repo/doca/latest/rhel\${releasever_major}/\${basearch}/
enabled=1
gpgcheck=0
EOF
```

@ja:RHEL9の場合の設定例
@en:Example configuration for RHEL9
```
# cat > /etc/yum.repos.d/doca.repo <<EOF
[doca]
name=DOCA Online Repo
baseurl=https://linux.mellanox.com/public/repo/doca/latest/rhel9.6/\${basearch}/
enabled=1
gpgcheck=0
EOF
```

@ja:***DOCAパッケージのインストール***
@en:***Installation of DOCA packages***

@ja{
NVIDIAから配布されているDOCAパッケージのうち、必要なものをインストールします。
以下の例の通り、`kernel-module-extra-<KERNEL VERSION>`（インストール済みであるはず）と、`doca-ofed`および`doca-extra`をインストールしてください。
}
@en{
Install the necessary components from the DOCA package distributed by NVIDIA.
As shown in the example below, please install `kernel-module-extra-<KERNEL VERSION>` (which should already be installed), `doca-ofed`, and `doca-extra`.
}
```
# dnf install -y kernel-modules-extra-$(uname -r)
# dnf install -y doca-ofed doca-extra
```

@ja:***NVMEドライバのビルド***
@en:***Building the NVME driver***
@ja{
NVIDIAから配布されているDOCA(OFED)パッケージにもnvmeドライバは含まれているのですが、
このドライバはGPU-Direct Storageの有効化に必要な`--with-gds`オプション付きでビルド
されていません。

そのため、このままではGPU-Direct SQLを実行できないため、ドライバの再コンパイルを行います。
手順はスクリプト化されており、以下のように`/opt/mellanox/doca/tools/doca-kernel-support`を
実行します。

!!! Note
    RHEL10向けのDOCAパッケージでは、`doca-ofed`をインストールした時点でカーネルモジュールがDKMS(`mlnx-ofa_kernel-dkms`など)
    によってビルドされますが、これも`--with-gds`オプションなしでビルドされたものであり、`nvme`ドライバも置き換わりません。
    したがって、RHEL10でも以下の手順は必要です。（`doca-kernel-support`でビルドしたモジュールの方が優先して使用されます）

!!! Tips
    `doca-kernel-support`がビルドしたカーネルモジュールは署名されていません。
    ビルドログに`SSL error ... No such file or directory`というメッセージが出力されますが、これは署名鍵が存在しないためで、
    UEFI Secure Bootが無効であれば問題ありません。Secure Bootが有効なシステムでは、これらのモジュールをロードする事ができません。

    また、ここでビルドしたモジュールは特定のカーネルバージョン専用です。カーネルを更新した場合は、本節の手順を再度実行してください。
}
@en{
Although the DOCA (OFED) package distributed by NVIDIA includes the NVMe driver,
this driver is not built with the `--with-gds` option, which is necessary to enable GPU-Direct Storage.

So, we need to recompiler the driver to turn on GPU-Direct SQL.
The procedure is fully scripted and can be executed as follows: `/opt/mellanox/doca/tools/doca-kernel-support`.

!!! Note
    With the DOCA packages for RHEL10, kernel modules are built by DKMS (`mlnx-ofa_kernel-dkms` and so on) when `doca-ofed` is installed,
    however, they are also built without the `--with-gds` option, and the `nvme` driver is not replaced.
    So, the following steps are also required on RHEL10. (The modules built by `doca-kernel-support` take precedence.)

!!! Tips
    The kernel modules built by `doca-kernel-support` are not signed.
    The build logs contain `SSL error ... No such file or directory` messages because no signing key exists; it is harmless
    as long as UEFI Secure Boot is disabled. These modules cannot be loaded on systems with Secure Boot enabled.

    The modules built here are specific to the kernel version. When you update the kernel, run the steps in this section again.
}

```
# /opt/mellanox/doca/tools/doca-kernel-support
doca-kernel-support: Building under /tmp/DOCA.EhUCIyOzbU
           :
doca-kernel-support: Rebuilding kernel modules
doca-kernel-support: Building mlnx-ofa_kernel under /tmp/DOCA.EhUCIyOzbU/build/mlnx-ofa_kernel with log /tmp/DOCA.EhUCIyOzbU/logs/mlnx-ofa_kernel.log
doca-kernel-support: Building iser under /tmp/DOCA.EhUCIyOzbU/build/iser with log /tmp/DOCA.EhUCIyOzbU/logs/iser.log
doca-kernel-support: Building isert under /tmp/DOCA.EhUCIyOzbU/build/isert with log /tmp/DOCA.EhUCIyOzbU/logs/isert.log
doca-kernel-support: Building srp under /tmp/DOCA.EhUCIyOzbU/build/srp with log /tmp/DOCA.EhUCIyOzbU/logs/srp.log
doca-kernel-support: Building mlnx-nfsrdma under /tmp/DOCA.EhUCIyOzbU/build/mlnx-nfsrdma with log /tmp/DOCA.EhUCIyOzbU/logs/mlnx-nfsrdma.log
doca-kernel-support: Building mlnx-nvme under /tmp/DOCA.EhUCIyOzbU/build/mlnx-nvme with log /tmp/DOCA.EhUCIyOzbU/logs/mlnx-nvme.log
doca-kernel-support: Building virtiofs under /tmp/DOCA.EhUCIyOzbU/build/virtiofs with log /tmp/DOCA.EhUCIyOzbU/logs/virtiofs.log
doca-kernel-support: Building knem under /tmp/DOCA.EhUCIyOzbU/build/knem with log /tmp/DOCA.EhUCIyOzbU/logs/knem.log
doca-kernel-support: Building xpmem under /tmp/DOCA.EhUCIyOzbU/build/xpmem with log /tmp/DOCA.EhUCIyOzbU/logs/xpmem.log
doca-kernel-support: Building kernel-mft under /tmp/DOCA.EhUCIyOzbU/build/kernel-mft with log /tmp/DOCA.EhUCIyOzbU/logs/kernel-mft.log
doca-kernel-support: Creating a rpm meta package:
doca-kernel-support: Creating a package repository in /tmp/DOCA.EhUCIyOzbU/repo/usr/share/doca-host-25.07-0.9.7.0/Modules/6.12.0-55.41.1.el10_0.x86_64
doca-kernel-support: Built single package: /tmp/DOCA.EhUCIyOzbU/doca-kernel-repo-25.07.0.9.7.0-1.kver.6.12.0.55.41.1.el10.0.x86.64.x86_64.rpm
doca-kernel-support: Done
Now you should install the generated single repository package to make its
files available:

  rpm -Uvh /tmp/DOCA.EhUCIyOzbU/doca-kernel-repo-25.07.0.9.7.0-1.kver.6.12.0.55.41.1.el10.0.x86.64.x86_64.rpm

After installing the package, doca-kernel-6.12.0.55.41.1.el10.0.x86.64 metapackage should be available.

Next steps could probably be:
  dnf makecache

Then, install ofed packages (e.g. doca-all, doca-ofed):
        dnf install doca-ofed-userspace
        dnf install --disablerepo=doca doca-kernel-6.12.0.55.41.1.el10.0.x86.64
```
@ja{
スクリプトが正常終了すると、この次に行うべき処理を提示してくれます。
まず、再ビルドしたkernel moduleを含むローカルリポジトリを構築するために`doca-kernel-<KERNEL_VERSION>`を
インストールします。
}
@en{
Once the script finishes successfully, it will suggest the next steps you should take.
First, install `doca-kernel-<KERNEL_VERSION>` to build a local repository containing the rebuilt kernel module.
}

```
[root@saba ~]# rpm -Uvh /tmp/DOCA.EhUCIyOzbU/doca-kernel-repo-25.07.0.9.7.0-1.kver.6.12.0.55.41.1.el10.0.x86.64.x86_64.rpm
Verifying...                          ################################# [100%]
Preparing...                          ################################# [100%]
Updating / installing...
   1:doca-kernel-repo-25.07.0.9.7.0-1.################################# [100%]
```

@ja{
次いで、`doca-kernel-support`スクリプトの指示に従って`doca-kernel-<KERNEL_VERSION>`および、
`kmod-mlnx-nvme`と`kmod-mlnx-nfsrdma`パッケージをインストールします。
}
@en{
Next, install the `doca-kernel-<KERNEL_VERSION>`, `kmod-mlnx-nvme` and `kmod-mlnx-nfsrdma` packages
according to the `doca-kernel-support` script output.
}

```
# dnf makecache
# dnf install doca-ofed-userspace
# dnf install --disablerepo=doca doca-kernel-6.12.0.55.41.1.el10.0.x86.64
# dnf install --disablerepo=doca kmod-mlnx-nvme kmod-mlnx-nfsrdma
```

@ja{
`modinfo`コマンドを用いて`nvme`モジュールの情報を出力してみます。
このカーネルモジュールが`extra/mlnx-nvme/host`ディレクトリ配下にインストールされていれば成功です。
（OS標準のINBOXドライバは`kernel/drivers/nvme/host`配下に格納されています。）
}
@en{
Confirm location of the `nvme` kernel module using `modinfo` command.
It was successfull installed if this kernel module is installed at `extra/mlnx-nvme/host` directory.
(The OS default INBOX driver is stored at `kernel/drivers/nvme/host`.)
}

```
# modinfo nvme
filename:       /lib/modules/6.12.0-55.41.1.el10_0.x86_64/extra/mlnx-nvme/host/nvme.ko
description:    NVMe host PCIe transport driver
version:        1.0
license:        GPL
author:         Matthew Wilcox <willy@linux.intel.com>
rhelversion:    10.0
srcversion:     951B0D9C33E4E9A9D30FF50
alias:          pci:v*d*sv*sd*bc01sc08i02*
alias:          pci:v0000106Bd00002005sv*sd*bc*sc*i*
           :
```

@ja{
`dracut`コマンドでブートイメージを更新し、新しい`nvme`ドライバを反映させるためにシステムを再起動します。
}
@en{
Update the boot image using `dracut` command and restart the system to reflect the new `nvme` driver.
}

```
# dracut -f
# shutdown -r now
```

@ja:## CUDA Toolkitのインストール
@en:## CUDA Toolkit Installation

@ja{
本節ではCUDA Toolkitのインストールについて説明します。 既に最新のCUDA Toolkitをインストール済みである場合、本節の初期設定と合致しているかどうか確認してください。
}
@en{
This section introduces the installation of CUDA Toolkit. If you already installed the latest CUDA Toolkit, you can check whether your installation is identical with the configuration described in this section.
}
@ja{
NVIDIAはCUDA Toolkitのインストールに２通りの方法を提供しています。一つは自己実行型アーカイブ（runfile）によるもの。もう一つはRPMパッケージによるもので、PG-StromのセットアップにはRPMパッケージによるインストールを推奨します。
}
@en{
NVIDIA offers two approach to install CUDA Toolkit; one is by self-extracting archive (runfile), and the other is by RPM packages.
We recommend the RPM installation for PG-Strom setup.
}

@ja{
CUDA Toolkitのインストール用パッケージはNVIDIA DEVELOPER ZONEからダウンロードする事ができます。 適切なOS、アーキテクチャ、ディストリビューション、バージョンを指定し、『rpm(network)』版を選択してください。
}
@en{
You can download the installation package for CUDA Toolkit from NVIDIA DEVELOPER ZONE. Choose your OS, architecture, distribution and version, then choose "rpm(network)" edition.
}

![CUDA Toolkit download](./img/cuda-download.png)

@ja{
『rpm(network)』を選択すると、リポジトリを登録し、ネットワーク経由でパッケージをインストールするためのシェルコマンドが表示されます。ガイダンス通りにインストールを進めてください。
以下の例は、RHEL10にCUDA Toolkit 13.5をインストールするものです。
}

@en{
Once you choose the "rpm(network)" option, it shows a few step-by-step shell commands to register the CUDA repository and install the packages.
Run the installation according to the guidance.
The example below shows the steps to install CUDA Toolkit 13.5 on RHEL10 environment.
}

```
# dnf config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/rhel10/x86_64/cuda-rhel10.repo
# dnf clean all
# dnf install cuda-toolkit-13-5
```

@ja{
CUDA Toolkitのインストールに続いて、ドライバをインストールのためのコマンドが２種類表示されています。
ここでは**オープンソース版のnvidia-driver**を使用してください。オープンソース版のみがGPUDirect Storage機能をサポートしており、PG-StromのGPU-Direct SQLは本機能を利用しています。
}

@en{
Next to the installation of the CUDA Toolkit, two types of commands are introduced to install the nvidia driver.

Please use the open source version of nvidia-driver here. Only the open source version supports the GPUDirect Storage feature, and PG-Strom's GPU-Direct SQL utilizes this feature.
}

```
-- For RHEL9
# dnf module install nvidia-driver:open-dkms
-- For RHEL10
# dnf install nvidia-open
```

@ja{
続いて、GPU-Direct Storage(GDS)を利用するためのドライバモジュール<code>nvidia-gds</code>をインストールします。
パッケージ名に続いてCUDA Toolkitのバージョンと同一のバージョン名を指定してください。
}
@en{
Next, install the driver module <code>nvidia-gds</code> for the GPU-Direct Storage (GDS).
Please specify the same version name as the CUDA Toolkit version after the package name.
}

```
# dnf install nvidia-gds-13-5
```

@ja{
!!! Tips
    **RHEL10でのnvidia-openパッケージについて**

    RHEL10では、`nvidia-gds`パッケージの依存関係として、オープンソース版ドライバのカーネルモジュール（`kmod-nvidia-open-dkms`）や
    `nvidia-smi`コマンドを含むCUDAドライバ（`nvidia-driver-cuda`）、GPUDirect Storage用の`nvidia-fs`モジュールがインストールされます。
    そのため、`nvidia-open`パッケージのインストールは省略する事ができます。
    `nvidia-open`パッケージは`nvidia-settings`などのGUIツールを含み、GTKやGStreamerなど100個以上の依存パッケージをインストールするため、
    デスクトップ環境を使用しないサーバでは省略しても構いません。
}
@en{
!!! Tips
    **About nvidia-open package on RHEL10**

    On RHEL10, `nvidia-gds` package installs the kernel module of the open source driver (`kmod-nvidia-open-dkms`),
    the CUDA driver including `nvidia-smi` command (`nvidia-driver-cuda`), and the `nvidia-fs` module for GPUDirect Storage, as its dependencies.
    So, you can omit the installation of `nvidia-open` package.
    `nvidia-open` package contains GUI tools like `nvidia-settings`, and installs more than 100 dependent packages such as GTK or GStreamer,
    so you can skip it on servers without desktop environment.
}

@ja{
正常にインストールが完了すると、`/usr/local/cuda`配下にCUDA Toolkitが導入されています。
}

@en{
Once installation completed successfully, CUDA Toolkit is deployed at `/usr/local/cuda`.
}

```
# ls /usr/local/cuda/
bin                compute-sanitizer  EULA.txt  extras   gds     include
lib64              man                nvml      nvvm     share   src
targets            version.json
```

@ja{
インストールが完了したら、GPUが正しく認識されている事を確認してください。`nvidia-smi`コマンドを実行すると、以下の出力例のように、システムに搭載されているGPUの情報が表示されます。
}
@en{
Once installation gets completed, ensure the system recognizes the GPU devices correctly.
`nvidia-smi` command shows GPU information installed on your system, as follows.
}

```
# nvidia-smi
Sat Dec  5 23:10:54 2026
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 620.70.10              KMD Version: 620.70.10     CUDA UMD Version: 13.5     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA H100 PCIe               Off |   00000000:42:00.0 Off |                    0 |
| N/A   33C    P0             47W /  350W |       0MiB /  81559MiB |      0%      Default |
|                                         |                        |             Disabled |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|  No running processes found                                                             |
+-----------------------------------------------------------------------------------------+
```

@ja{
!!! Tips
    **NVSwitch搭載システムの追加設定**
    
    複数のGPUを搭載し、それらのインターコネクトにNVSwitchを使用するシステムでは、`nvidia-fabricmanager`モジュールの追加インストールが必要です。このパッケージがインストールされていない場合、CUDAの初期化を行う`cuInit()`が`CUDA_ERROR_SYSTEM_NOT_READY`エラーで失敗し、PG-Stromを起動する事ができません。
    以下のコマンドで`nvidia-fabricmanager`を追加インストールしてください。
    [(参考情報)](https://docs.nvidia.com/gpudirect-storage/troubleshooting-guide/index.html#cuda-error-system-not-ready-after-installation)
}
@en{
!!! Tips
    **Additional configurations for systems with NVSwitch**

    For systems with multiple GPUs that use NVSwitch for interconnect them, the `nvidia-fabricmanager` module must be installed.
    If this package is not installed, `cuInit()`, which initializes CUDA, will fail with the `CUDA_ERROR_SYSTEM_NOT_READY` error, and PG-Strom will not start. 
    Run the following commands to install the `nvidia-fabricmanager` package.
    [(source)](https://docs.nvidia.com/gpudirect-storage/troubleshooting-guide/index.html#cuda-error-system-not-ready-after-installation)
}
```
# dnf install nvidia-fabricmanager
# systemctl enable nvidia-fabricmanager.service
# systemctl start nvidia-fabricmanager.service
```

@ja:### GPUDirect Storageの確認
@en:### Check GPUDirect Storage status

@ja{
上記の手順でCUDA Toolkitのインストールが完了すると、GPUDirect Storageが利用可能な状態となっているはずです。
以下の通り、`gdscheck`ツールを用いてストレージデバイス毎のコンフィグを確認してください。
`DRIVER CONFIGURATION`の各項目に`nvfs`と表示されているストレージは、`nvidia-fs`ドライバを介したGPUDirect Storageが利用可能です。`compat`のみの場合は、CPUのバウンスバッファを経由する互換モードでの動作となります。
（この例では`nvme-rdma`カーネルモジュールをロードしていないため、`NVMeOF`は`compat`のみとなっています）
}
@en{
After the installation of CUDA Toolkit according to the steps above, your system will become ready for the GPUDirect Storage.
Run `gdscheck` tool to confirm the configuration for each storage devices, as follows.
Storage types reported as `nvfs` in the `DRIVER CONFIGURATION` can use GPUDirect Storage via the `nvidia-fs` driver. If only `compat` is reported, it works in the compatibility mode via CPU bounce buffers.
(This example does not load the `nvme-rdma` kernel module, therefore, `NVMeOF` is reported as `compat` only)
}

```
# /usr/local/cuda/gds/tools/gdscheck -p
 GDS release version: 1.20.0.107
 nvidia_fs version:  2.31 nvidia_fs minimum version: 2.12
 Platform: x86_64
 ============
 ENVIRONMENT:
 ============
 =====================
 DRIVER CONFIGURATION:
 =====================
 NVMe               : nvfs, compat
 NVMeOF             : compat
 SCSI               : compat
 ScaleFlux CSD      : compat
 NVMesh             : compat
 DDN EXAScaler      : compat
 IBM Spectrum Scale : compat
 NFS                : compat
 BeeGFS             : compat
 ScaTeFS            : compat
 VIRTIOFS           : compat
 PanFS              : compat
 WekaFS             : compat
 Userspace RDMA     : Unsupported
 --Mellanox PeerDirect       : Disabled
 --rdma library              : Not Loaded (libcufile_rdma.so)
 --rdma devices              : Not configured
 --rdma_multipath            : Disabled 
 --rdma_health_monitor       : Not initialized
 --rdma_dev_addr_list_status : Up: 0 Down: 0
 =====================
 CUFILE CONFIGURATION:
 =====================
 properties.use_pci_p2pdma : false
 properties.use_compat_mode : true
 properties.force_compat_mode : false
 properties.gds_rdma_write_support : true
 properties.use_poll_mode : false
 properties.poll_mode_max_size_kb : 4
 properties.max_batch_io_size : 128
 properties.max_batch_io_timeout_msecs : 5
 properties.max_direct_io_size_kb : 16384
 properties.max_device_cache_size_kb : 393216
 properties.per_buffer_cache_size_kb : 16384
 properties.max_device_pinned_mem_size_kb : 33554432
 properties.posix_pool_slab_size_kb : 4 1024 16384 
 properties.posix_pool_slab_count : 128 64 64 
 properties.gpu_bounce_buffer_slab_size_kb : 1024 8192 16384 65536 
 properties.gpu_bounce_buffer_slab_count : 128 8 4 2 
 properties.rdma_peer_affinity_policy : RoundRobin
 properties.rdma_dynamic_routing : 0
 properties.rdma_multipath_enabled : false
 properties.rdma_max_backup_devices : 2
 properties.rdma_io_retry_count : 3
 properties.rdma_io_retry_delay_ms : 100
 properties.rdma_failback_enabled : true
 properties.rdma_failback_delay_ms : 100
 properties.rdma_health_check_interval_ms : 100
 properties.rdma_async_event_monitoring : true
 properties.rdma_unhealthy_threshold : 3
 fs.generic.posix_unaligned_writes : false
 fs.lustre.posix_gds_min_kb: 0
 fs.lustre.use_pci_p2pdma : false
 properties.vanilla_posix_io_mode : false
 properties.gds_fallback_io : false
 fs.beegfs.posix_gds_min_kb: 0
 fs.beegfs.use_pci_p2pdma : false
 fs.scatefs.posix_gds_min_kb: 0
 fs.scatefs.use_pci_p2pdma : false
 fs.weka.rdma_write_support: false
 fs.nfs.use_pci_p2pdma : false
 fs.gpfs.gds_write_support: true
 fs.gpfs.gds_async_support: true
 fs.gpfs.use_pci_p2pdma : false
 fs.virtiofs.use_pci_p2pdma : false
 fs.panfs.use_pci_p2pdma : false
 profile.cufile_stats : 0
 miscellaneous.api_check_aggressive : false
 sparse.p2p_compat_enable : true
 sparse.min_p2pdma_threshold_kb : 16
 miscellaneous.enable_static_routing : false
 miscellaneous.static_routing_filepath : /etc/cufile-static-topology.json
 miscellaneous.enable_static_config : false
 miscellaneous.static_config_filepath : /etc/cufile-static-config.json
 properties.allow_rdma_token_reset : false
 miscellaneous.rdma_token_reset_timeout_secs : 30
 execution.max_io_threads : 4
 execution.max_io_queue_depth : 128
 execution.parallel_io : true
 execution.min_io_threshold_size_kb : 8192
 execution.max_request_parallelism : 4
 properties.force_odirect_mode : false
 properties.prefer_iouring : false
 block.raid.use_pci_p2pdma : false
 block.raid1.use_pci_p2pdma : false
 block.raid10.use_pci_p2pdma : false
 block.nvme.use_pci_p2pdma : false
 block.nvmeof.use_pci_p2pdma : false
 =========
 GPU INFO:
 =========
 GPU index 0 NVIDIA H100 PCIe bar:1 bar size (MiB):131072 supports GDS, IOMMU State: Disabled
 ==============
 PLATFORM INFO:
 ==============
 IOMMU: disabled
 Nvidia Driver Info Status: Supported(Nvidia Open Driver Installed)
 Cuda Driver Version Installed:  13050
 Platform: AS -2015CS-TNR, Arch: x86_64(Linux 6.12.0-264.22.1.el10_3.x86_64)
 Platform verification succeeded
```

@ja{
!!! Tips
    **RAIDを使用する場合の追加設定**
    
    GPUDirect Storageを利用してSoftware RAID (md-raid0) 区画からデータを読み出す場合、
    以下の一行を`/lib/udev/rules.d/63-md-raid-arrays.rules` 設定に追加する必要があります。
    
    ```
    IMPORT{program}="/usr/sbin/mdadm --detail --export $devnode"
    ```
    
    その後、設定を反映させるためにシステムを再起動してください。
    詳しくは[NVIDIA GPUDirect Storage Installation and Troubleshooting Guide](https://docs.nvidia.com/gpudirect-storage/troubleshooting-guide/index.html#adding-udev-rules)を参照してください。
}

@en{
!!! Tips
    **Additional configuration for RAID volume**
    
    For data reading from software RAID (md-raid0) volumes by GPUDirect Storage,
    the following line must be added to the `/lib/udev/rules.d/63-md-raid-arrays.rules` configuration file.
    
    ```
    IMPORT{program}="/usr/sbin/mdadm --detail --export $devnode"
    ```
    
    Then reboot the system to ensure the new configuration.
    See [NVIDIA GPUDirect Storage Installation and Troubleshooting Guide](https://docs.nvidia.com/gpudirect-storage/troubleshooting-guide/index.html#adding-udev-rules) for the details.
}

@ja:### PCI Bar1メモリの設定
@en:### PCI Bar1 Memory Configuration

@ja{
GPU-Direct SQLは、GPUデバイスメモリをホストシステム上のPCI BAR1領域（物理アドレス空間）にマップし、そこをDestinationとするP2P-RDMA要求をNVME機器に対して行う事で、ロスのない高速なデータ読出しを実現します。

十分な多重度を持ったP2P-RDMAを行うには、GPUがバッファをマップするのに十分なPCI BAR1領域を有している必要があります。大半のGPUではPCI BAR1領域の大きさは固定で、PG-Stromにおいては、それがGPUデバイスメモリのサイズを上回っている製品を推奨しています。

しかし、一部のGPU製品においては『動作モード』を切り替える事でPCI BAR1領域のサイズを切り替える事ができるものが存在します。お使いのGPUがそれに該当する場合は、[NVIDIA Display Mode Selector Tool](https://developer.nvidia.com/displaymodeselector)を参照の上、PCI BAR1領域のサイズを最大化するモードへと切り替えてください。

2023年12月時点では、以下のGPUの場合にNVIDIA Display Mode Selector Toolを利用して***Display Off**モードへと切り替える必要があります。
}
@en{
GPU-Direct SQL maps GPU device memory to the PCI BAR1 region (physical address space) on the host system, and sends P2P-RDMA requests to NVME devices with that as the destination for the shortest data transfer.

To perform P2P-RDMA with sufficient multiplicity, the GPU must have enough PCI BAR1 space to map the device buffer. The size of the PCI BAR1 area is fixed for most GPUs, and PG-Strom recommends products whose size exceeds the GPU device memory size.

However, some GPU products allow to change the size of the PCI BAR1 area by switching the operation mode. If your GPU is either of the following, refer to the [NVIDIA Display Mode Selector Tool](https://developer.nvidia.com/displaymodeselector) and switch to the mode that maximizes the PCI BAR1 area size.
}

- NVIDIA L40S
- NVIDIA L40
- NVIDIA A40
- NVIDIA RTX 6000 Ada
- NVIDIA RTX A6000
- NVIDIA RTX A5500
- NVIDIA RTX A5000

@ja{
システムに搭載されているGPUのメモリサイズやPCI BAR1サイズを確認するには、`nvidia-smi -q`コマンドを利用します。以下のように、メモリ関連の状態が表示されます。
}
@en{
To check the GPU memory size and PCI BAR1 size installed in the system, use the `nvidia-smi -q` command. Memory-related status is displayed as shown below.
}
```
$ nvidia-smi -q
        :
    FB Memory Usage
        Total                             : 46068 MiB
        Reserved                          : 685 MiB
        Used                              : 4 MiB
        Free                              : 45377 MiB
    BAR1 Memory Usage
        Total                             : 65536 MiB
        Used                              : 1 MiB
        Free                              : 65535 MiB
        :
```

@ja:###`/etc/cufile.json`の編集
@en:###Edit `/etc/cufile.json`
@ja{
GPUダイレクトSQLが内部的に利用するcuFileライブラリの設定ファイル `/etc/cufile.json` を編集します。

JSON形式で記述されたコンフィグのうち、`"execution"`セクションの`"parallel_io"`の値を`false`に変更します。
}
@en{
Edit the configuration file `/etc/cufile.json`, which is used internally by GPU Direct SQL.

In the JSON-formatted configuration, change the value of `"parallel_io"` in the `"execution"` section to `false`, from the default value (`true`).
}
```
  "execution" : {
          :
      // enable support for parallel IO
      "parallel_io" : false,
          :
  },
```
@ja{
!!! Tips
    cuFileは一定サイズ（デフォルト8MB）よりも大きなI/Oリクエストを分割し、内部のスレッドプールを使用して、複数のI/O要求を並行して実行します。
    これはシングルスレッドのGPUアプリケーションがI/Oを効率的に実行するには有効な仕組みですが、PG-Stromのようにマルチスレッド化されており、細分化されたI/O要求を同時並行で実行するようなアプリケーションにとっては、却ってオーバーヘッドが大きくなってしまいます。
    そのため、PG-StromではcuFileのParallel-I/O機能を無効化する事を推奨しています。
}
@en{
!!! Tips
    cuFile splits I/O requests larger than a certain size (default 8MB) and uses an internal thread pool to execute multiple I/O requests in parallel.
    While this is an effective mechanism for single-threaded GPU applications to perform I/O efficiently, it actually increases overhead for applications like PG-Strom, which are multi-threaded and execute finely granular I/O requests concurrently.
    Therefore, PG-Strom recommends disabling cuFile's Parallel-I/O functionality.
}

@ja:##HeteroDB 拡張モジュール
@en:##HeteroDB extra modules

@ja{
PG-Stromほか関連パッケージは[HeteroDB Software Distribution Center](https://heterodb.github.io/swdc/)から配布されています。
これらのソフトウェアを入手するために、HeteroDB-SWDCのリポジトリ定義をyumシステムに追加する必要があります。
}
@en{
PG-Strom and related packages are distributed from [HeteroDB Software Distribution Center](https://heterodb.github.io/swdc/).
You need to add a repository definition of HeteroDB-SWDC for you system to obtain these software.
}

@ja{
HeteroDB-SWDCリポジトリの定義はheterodb-swdcパッケージにより提供されます。
Webブラウザなどで[HeteroDB Software Distribution Center](https://heterodb.github.io/swdc/)へアクセスし、ページの先頭にリンクの記載されている`heterodb-swdc`パッケージをダウンロードしてインストールしてください。（RHEL10の場合は`heterodb-swdc-1.3-1.el10.noarch.rpm`）
heterodb-swdcパッケージがインストールされると、HeteroDB-SWDCからソフトウェアを入手するためのyumシステムへの設定が追加されます。
}
@en{
`heterodb-swdc` package provides the repository definition of HeteroDB-SWDC.
Access to the [HeteroDB Software Distribution Center](https://heterodb.github.io/swdc/) using Web browser, download the `heterodb-swdc` package on top of the file list, then install this package. (Use `heterodb-swdc-1.3-1.el10.noarch.rpm` for RHEL10)
Once heterodb-swdc package gets installed, yum system configuration is updated to get software from the HeteroDB-SWDC repository.
}
@ja{
以下のようにheterodb-swdcパッケージをインストールします。
}
@en{
Install the `heterodb-swdc` package as follows.
}

```
# dnf install https://heterodb.github.io/swdc/yum/rhel10-noarch/heterodb-swdc-1.3-1.el10.noarch.rpm
```

@ja{
`heterodb-extra`モジュールは、PG-Stromに以下の機能を追加します。

- マルチGPUの対応
- GPUダイレクトSQL
- GiSTインデックス対応
- ライセンス管理機能

これらの機能を使用せず、オープンソース版の機能のみを使用する場合は `heterodb-extra` モジュールのインストールは不要です。
本節の内容は読み飛ばして構いません。
}
@en{
`heterodb-extra` module enhances PG-Strom the following features.

- multi-GPUs support
- GPUDirect SQL
- GiST index support on GPU
- License management

If you don't use the above features, only open source modules, you don't need to install the `heterodb-extra` module here.
Please skip this section.
}

@ja{
以下のように、SWDCから`heterodb-extra`パッケージをインストールしてください。
}
@en{
Install the `heterodb-extra` package, downloaded from the SWDC, as follows.
}
```
# dnf install heterodb-extra
```

@ja:### ライセンスの有効化
@en:### License activation

@ja{
`heterodb-extra`モジュールの全ての機能を利用するには、HeteroDB社が提供するライセンスの有効化が必要です。ライセンスなしで運用する事も可能ですが、その場合、下記の機能が制限を受けます。

- マルチGPUの利用
- GPUダイレクトSQLにおける複数NVME-SSDによるストライピング(md-raid0)
- GPUダイレクトSQLにおけるNVME-oFデバイスの利用
- GPU版PostGISにおけるGiSTインデックスの利用
}

@en{
License activation is needed to use all the features of `heterodb-extra`, provided by HeteroDB,Inc. You can operate the system without license, but features below are restricted.

- Multiple GPUs support
- Striping of NVME-SSD drives (md-raid0) on GPUDirect SQL
- Support of NVME-oF device on GPUDirect SQL
- Support of GiST index on GPU-version of PostGIS workloads
}


@ja{
ライセンスファイルは以下のような形式でHeteroDB社から入手する事ができます。
}
@en{
You can obtain a license file, like as a plain text below, from HeteroDB,Inc.
}
```
IAgIVdKxhe+BSer3Y67jQW0+uTzYh00K6WOSH7xQ26Qcw8aeUNYqJB9YcKJTJb+QQhjmUeQpUnboNxVwLCd3HFuLXeBWMKp11/BgG0FSrkUWu/ZCtDtw0F1hEIUY7m767zAGV8y+i7BuNXGJFvRlAkxdVO3/K47ocIgoVkuzBfLvN/h9LffOydUnHPzrFHfLc0r3nNNgtyTrfvoZiXegkGM9GBTAKyq8uWu/OGonh9ybzVKOgofhDLk0rVbLohOXDhMlwDl2oMGIr83tIpCWG+BGE+TDwsJ4n71Sv6n4bi/ZBXBS498qShNHDGrbz6cNcDVBa+EuZc6HzZoF6UrljEcl=
----
VERSION:2
SERIAL_NR:HDB-TRIAL
ISSUED_AT:2019-05-09
EXPIRED_AT:2019-06-08
GPU_UUID:GPU-a137b1df-53c9-197f-2801-f2dccaf9d42f
```

@ja{
これを `/etc/heterodb.license` にコピーし、PostgreSQLを再起動します。

以下のようにPostgreSQLの起動ログにライセンス情報が出力され、ライセンスの有効化が行われた事が分かります。
}
@en{
Copy the license file to `/etc/heterodb.license`, then restart PostgreSQL.

The startup log messages of PostgreSQL dumps the license information, and it tells us the license activation is successfully done.
}

```
    :
 LOG:  HeteroDB Extra module loaded [api_version=20250316,cufile=on,nvme_strom=off,nvidia-fs=on,githash=9ab855a77575cfc2ee5627a42577a51e7bb6b7d6]
 LOG:  HeteroDB License: { "version" : 2, "serial_nr" : "HDB-TRIAL", "issued_at" : "2026-12-06", "expired_at" : "2039-12-31", "nr_gpus" : 1, "gpus" : [ { "uuid" : "GPU-156b86ad-864c-d97d-4729-5c3405d88e76" } ]}
 LOG:  PG-Strom version 6.2.0 built for PostgreSQL 18 (githash: 0ce4797e3f8702c87ce813282562990da8b9ad39::local_changes)
    :
```

@ja:## PostgreSQLのインストール
@en:## PostgreSQL Installation

@ja{
本節ではRPMによるPostgreSQLのインストールについて紹介します。
ソースからのインストールに関しては既にドキュメントが数多く存在し、`./configure`スクリプトのオプションが多岐にわたる事から、ここでは紹介しません。
}
@en{
This section introduces PostgreSQL installation with RPM.
We don't introduce the installation steps from the source because there are many documents for this approach, and there are also various options for the `./configure` script.
}

@ja{
Linuxディストリビューションの配布するパッケージにもPostgreSQLは含まれていますが、必ずしも最新ではなく、PG-Stromの対応バージョンよりも古いものである事が多々あります。例えば、Red Hat Enterprise Linux 7.xで配布されているPostgreSQLはv9.2.xですが、これはPostgreSQLコミュニティとして既にEOLとなっているバージョンです。
}
@en{
PostgreSQL is also distributed in the packages of Linux distributions, however, it is not the latest one, and often older than the version which supports PG-Strom. For example, Red Hat Enterprise Linux 7.x distributes PostgreSQL v9.2.x series. This version had been EOL by the PostgreSQL community.
}
@ja{
PostgreSQL Global Development Groupは、最新のPostgreSQLおよび関連ソフトウェアの配布のためにyumリポジトリを提供しています。
EPELの設定のように、yumリポジトリの設定を行うだけの小さなパッケージをインストールし、その後、PostgreSQLやその他のソフトウェアをインストールします。
}
@en{
PostgreSQL Global Development Group provides yum repository to distribute the latest PostgreSQL and related packages.
Like the configuration of EPEL, you can install a small package to set up yum repository, then install PostgreSQL and related software.
}

@ja{
yumリポジトリ定義の一覧は [http://yum.postgresql.org/repopackages.php](http://yum.postgresql.org/repopackages.php) です。

PostgreSQLメジャーバージョンとLinuxディストリビューションごとに多くのリポジトリ定義がありますが、あなたのLinuxディストリビューション向けのPostgreSQL 15以降のものを選択する必要があります。
}
@en{
Here is the list of yum repository definition: [http://yum.postgresql.org/repopackages.php](http://yum.postgresql.org/repopackages.php).

Repository definitions are per PostgreSQL major version and Linux distribution. You need to choose the one for your Linux distribution, and for PostgreSQL v15 or later.
}

@ja{
以下のステップで PostgreSQL のインストールを行います。

- yumリポジトリの定義をインストール
- OS標準のPostgreSQLモジュールの無効化
- PostgreSQLパッケージのインストール

例えばPostgreSQL v18を使用する場合、PG-Stromのインストールには`postgresql18-server`および`postgresql18-devel`パッケージが必要です。

以下は、RHEL10においてPostgreSQL v18をインストールする手順の例です。
}
@en{
You can install PostgreSQL as following steps:

- Installation of yum repository definition.
- Disables the distribution's default PostgreSQL module
- Installation of PostgreSQL packages.

When PostgreSQL v18 is used for instance, installation of PG-Strom requires `postgresql18-server` and `postgresql18-devel` packages.

Below is the steps to install PostgreSQL v18 for RHEL10.
}

```
# dnf install -y https://download.postgresql.org/pub/repos/yum/reporpms/EL-10-x86_64/pgdg-redhat-repo-latest.noarch.rpm
# dnf install -y postgresql18-devel postgresql18-server
```

@ja{
!!! Note
    Red Hat Enterprise Linux 8.xまたは9.xの場合、パッケージ名`postgresql`がディストリビューション標準のものと競合してしまい、PGDG提供のパッケージをインストールする事ができません。そのため、`dnf -y module disable postgresql` コマンドを用いてディストリビューション標準の`postgresql`モジュールを無効化します。
    AppStream機能が改良されたたため、Red Hat Enterprise Linux 10系列においてこの操作は不要です。
}
@en{
!!! Note
    On the Red Hat Enterprise Linux 8.x or 9.x, the package name `postgresql` conflicts to the default one at the distribution, thus, unable to install the packages from PGDG. So, disable the `postgresql` module by the distribution, using `dnf -y module disable postgresql`.
    The AppStream feature was improved, Red Hat Enterprise Linux 10.x does not need this operation.
}
@ja:##libarrow/libparquetのインストール
@en:##libarrow/libparquet Installation

@ja{
PG-Strom v6.1以降では、ビルドとインストールに`libarrow`と`libparquet`が必要です。

Linuxディストリビューションの提供しているパッケージは古い場合があるため、[開発者コミュニティのガイダンス](https://arrow.apache.org/install/)にしたがって、`arrow-devel`パッケージと`parquet-devel`パッケージをインストールしてください。

ここまでのインストール手順との重複を除く、最小インストールに必要なステップは以下の通りです。
}
@en{
PG-Strom v6.1 and later requires `libarrow` and `libparquet` for building and installation.

Since the packages provided by the Linux distribution may be outdated, please follow the [developer community guidance](https://arrow.apache.org/install/) and install the `arrow-devel` and `parquet-devel` packages.

The steps required for a minimal installation, excluding any overlaps with the installation steps above, are as follows.
}
```
$ sudo dnf install -y https://packages.apache.org/artifactory/arrow/almalinux/$(cut -d: -f5 /etc/system-release-cpe | cut -d. -f1)/apache-arrow-release-latest.rpm
$ sudo dnf install -y arrow-devel
$ sudo dnf install -y parquet-devel
```

@ja:## PG-Stromのインストール
@en:## PG-Strom Installation

@ja{
本節ではPG-Stromのインストール方法について説明します。
推奨はRPMによるインストールですが、開発者向けにソースコードからのビルド方法についても紹介します。
}
@en{
This section introduces the steps to install PG-Strom.
We recommend RPM installation, however, also mention about the steps to build PG-Strom from the source code.
}

@ja:### RPMによるインストール
@en:### RPM Installation

@ja{
PG-Stromおよび関連パッケージは[HeteroDB Software Distribution Center](https://heterodb.github.io/swdc/)より配布されています。
既にyumシステムへリポジトリを追加済みであれば、それほど作業は多くありません。
}
@en{
PG-Strom and related packages are distributed from [HeteroDB Software Distribution Center](https://heterodb.github.io/swdc/).
If you repository definition has been added, not many tasks are needed.
}
@ja{
基盤となるPostgreSQLのバージョンごとに別個のPG-StromのRPMパッケージが準備されており、PostgreSQL v17用であれば`pg_strom-PG17`パッケージを、PostgreSQL v18用であれば`pg_strom-PG18`パッケージをインストールします。

これは、PostgreSQL拡張モジュールのバイナリ互換性に伴う制約です。
}
@en{
We provide individual RPM packages of PG-Strom for each PostgreSQL major version. `pg_strom-PG17` package is built for PostgreSQL v17, and `pg_strom-PG18` is also built for PostgreSQL v18.

It is a restriction due to binary compatibility of extension modules for PostgreSQL.
}

```
# dnf install -y pg_strom-PG18
```

@ja{
以上でパッケージのインストールは完了です。
}
@en{
That's all for package installation.
}

@ja:### ソースからのインストール
@en:### Installation from the source

@ja{
開発者向けに、ソースコードからPG-Stromをビルドする方法についても紹介します。
}
@en{
For developers, we also introduces the steps to build and install PG-Strom from the source code.
}

@ja:#### ソースコードの入手
@en:#### Getting the source code
@ja{
RPMパッケージと同様に、ソースコードのtarballを[HeteroDB Software Distribution Center](https://heterodb.github.io/swdc/)から入手する事ができます。

ただ、tarballのリリースにはある程度のタイムラグが生じてしまうため、最新の開発版を使いたい場合には[PG-StromのGitHubリポジトリ](https://github.com/heterodb/pg-strom)の`master`ブランチをチェックアウトする方法の方が好まれるかもしれません。
}
@en{
Like RPM packages, you can download tarball of the source code from [HeteroDB Software Distribution Center](https://heterodb.github.io/swdc/).
On the other hands, here is a certain time-lags to release the tarball, it may be preferable to checkout the master branch of [PG-Strom on GitHub](https://github.com/heterodb/pg-strom) to use the latest development branch.
}
```
$ git clone https://github.com/heterodb/pg-strom.git
Cloning into 'pg-strom'...
remote: Counting objects: 13797, done.
remote: Compressing objects: 100% (215/215), done.
remote: Total 13797 (delta 208), reused 339 (delta 167), pack-reused 13400
Receiving objects: 100% (13797/13797), 11.81 MiB | 1.76 MiB/s, done.
Resolving deltas: 100% (10504/10504), done.
```

@ja:#### PG-Stromのビルド
@en:#### Building the PG-Strom
@ja{
PG-Stromをビルドする時のコンフィグは、インストール先のPostgreSQLと厳密に一致していなければいけません。例えば、同じ構造体がビルド時のコンフィグによりPostgreSQLとPG-Stromで異なったレイアウトを持ってしまったとすれば、非常に発見の難しいバグを生み出してしまうかもしれません。 したがって、（一貫性のない状態を避けるため）PG-Stromは独自にconfigureスクリプトを走らせたりはせず、`pg_config`を使ってPostgreSQLのビルド時設定を参照します。

`pg_config`にパスが通っており、それがインストール先のPostgreSQLのものであれば、そのまま`make`、`make install`を実行します。
直接パスが通っていない場合は、`make`コマンドに`PG_CONFIG=...`パラメータを与え、`pg_config`のフルパスを渡します。
}
@en{
Configuration to build PG-Strom must match to the target PostgreSQL strictly. For example, if a particular `strcut` has inconsistent layout by the configuration at build, it may lead problematic bugs; not easy to find out.
Thus, not to have inconsistency, PG-Strom does not have own configure script, but references the build configuration of PostgreSQL using `pg_config` command.

If PATH environment variable is set to the `pg_config` command of the target PostgreSQL, run `make` and `make install`.
Elsewhere, give `PG_CONFIG=...` parameter on `make` command to tell the full path of the `pg_config` command.
}

```
$ cd pg-strom/src
$ make PG_CONFIG=/usr/pgsql-18/bin/pg_config
$ sudo make install PG_CONFIG=/usr/pgsql-18/bin/pg_config
```

@ja:### インストール後の設定
@en:### Post Installation Setup

@ja:### データベースクラスタの作成
@en:### Creation of database cluster

@ja{
データベースクラスタの作成が済んでいない場合は、`initdb`コマンドを実行してPostgreSQLの初期データベースを作成します。

RPMインストールにおけるデフォルトのデータベースクラスタのパスは`/var/lib/pgsql/<version number>/data`です。
`postgresql-alternatives`パッケージをインストールしている場合は、PostgreSQLのバージョンに拠らず`/var/lib/pgdata`で参照する事ができます。
}
@en{
Database cluster is not constructed yet, run `initdb` command to set up initial database of PostgreSQL.

The default path of the database cluster on RPM installation is `/var/lib/pgsql/<version number>/data`.
If you install `postgresql-alternatives` package, this default path can be referenced by `/var/lib/pgdata` regardless of the PostgreSQL version.
}
```
# su - postgres
$ /usr/pgsql-18/bin/initdb -D /var/lib/pgsql/18/data
            :
Success. You can now start the database server using:

    /usr/pgsql-18/bin/pg_ctl -D /var/lib/pgsql/18/data -l logfile start
```

@ja:### postgresql.confの編集
@en:### Setup postgresql.conf

@ja{
続いて、PostgreSQLの設定ファイルである `postgresql.conf` を編集します。

PG-Stromを動作させるためには、最低限、以下のパラメータの設定が必要です。
これ以外のパラメータについても、システムの用途や想定ワークロードを踏まえて検討してください。
}
@en{
Next, edit `postgresql.conf` which is a configuration file of PostgreSQL.
The parameters below should be edited at least to work PG-Strom.
Investigate other parameters according to usage of the system and expected workloads.
}

@ja{
- **shared_preload_libraries**
    - PG-Stromモジュールは`shared_preload_libraries`パラメータによりpostmasterプロセスの起動時にロードされる必要があります。オンデマンドでの拡張モジュールのロードはサポート対象外です。したがって、以下の設定項目は必須です。
    - ```shared_preload_libraries = '$libdir/pg_strom'```
- **max_worker_processes**
    - PG-Stromは数個のバックグラウンドワーカーを内部的に使用します。そのため、デフォルト値である 8 では、それ以外の処理に利用できるバックグラウンドワーカープロセス数があまりにも少なすぎてしまいます。
    - 以下のように、ある程度の余裕を持った値を設定すべきです。
    - ```max_worker_processes = 100```
- **shared_buffers**
    - ワークロードによりますが、`shared_buffers`の初期設定は非常に小さいため、PG-Stromが有効に機能する水準のデータサイズに対しては、ストレージへの読み書きが律速要因となってしまい、GPUの並列計算機能を有効に利用できない可能性があります。
    - 以下のように、ある程度の余裕を持った値を設定すべきです。
    - ```shared_buffers = 10GB```
    - 明らかにメモリサイズよりも大きなデータを処理する必要がある場合は、SSD-to-GPUダイレクトSQL実行の利用を検討してください。
- **work_mem**
    - ワークロードによりますが、`work_mem`の初期設定は非常に小さいため、解析系クエリで最適なクエリ実行計画が選択されない可能性があります。
    - 典型的な例は、ソート処理にオンメモリのクイックソートではなく、ディスクベースのマージソートを選択するといったものです。
    - 以下のように、ある程度の余裕を持った値を設定すべきです。
    - ```work_mem = 1GB```
}
@en{
- **shared_preload_libraries**
    - PG-Strom module must be loaded on startup of the postmaster process by the `shared_preload_libraries`. Unable to load it on demand. Therefore, you must add the configuration below.
    - ```shared_preload_libraries = '$libdir/pg_strom'```
- **max_worker_processes**
    - PG-Strom internally uses several background workers, so the default configuration (= 8) is too small for other usage. So, we recommand to expand the variable for a certain margin.
    - ```max_worker_processes = 100```
- **shared_buffers**
    - Although it depends on the workloads, the initial configuration of `shared_buffers` is too small for the data size where PG-Strom tries to work, thus storage workloads restricts the entire performance, and may be unable to work GPU efficiently.
    - So, we recommend to expand the variable for a certain margin.
    - ```shared_buffers = 10GB```
    - Please consider to apply **SSD-to-GPU Direct SQL Execution** to process larger than system's physical RAM size.
- **work_mem**
    - Although it depends on the workloads, the initial configuration of `work_mem` is too small to choose the optimal query execution plan on analytic queries.
    - An typical example is, disk-based merge sort may be chosen instead of the in-memory quick-sorting.
    - So, we recommend to expand the variable for a certain margin.
    - ```work_mem = 1GB```
}

@ja:### OSのリソース制限の拡張
@en:### Expand OS resource limits

@ja{
GPUダイレクトSQLを使用する場合は特に、同時に大量のファイルをオープンする事があるため、プロセスあたりファイルディスクリプタ数の上限を拡大しておく必要があります。

また、PostgreSQLのクラッシュ時に確実にコアダンプを生成できるよう、コアファイルのサイズ上限を制限しないことを推奨します。
}
@en{
GPU Direct SQL especially tries to open many files simultaneously, so resource limit for number of file descriptors per process should be expanded.

Also, we recommend not to limit core file size to generate core dump of PostgreSQL certainly on system crash.
}
@ja{
PostgreSQLをsystemd経由で起動する場合、リソース制限に関する設定はsystemdのドロップイン設定ファイルに記述します。

RPMによるインストールの場合、`/usr/lib/systemd/system/postgresql-XX.service.d/pg_strom.conf`に以下の内容が設定されます。
この設定を変更する場合は、パッケージの更新で上書きされないよう、`/etc/systemd/system/postgresql-XX.service.d/`ディレクトリに同名のファイルを作成して編集してください。（`/etc`配下の同名ファイルが優先されます）

環境変数 `CUDA_ENABLE_COREDUMP_ON_EXCEPTION` に関する設定がコメントアウトされています。これは開発者向けのオプションで、これを有効にして起動すると、GPU側でエラーが発生した場合にGPUのコアダンプを生成させる事ができます。詳しくは[CUDA-GDB:GPU core dump support](https://docs.nvidia.com/cuda/cuda-gdb/index.html#gpu-coredump)をご覧ください。
}
@en{
If PostgreSQL service is launched by systemd, you can put the configurations of resource limit on the drop-in configuration file of systemd.

RPM installation setups the configuration below at `/usr/lib/systemd/system/postgresql-XX.service.d/pg_strom.conf`.
If you want to modify the configuration, create a file with the same name under the `/etc/systemd/system/postgresql-XX.service.d/` directory and edit it, so as not to be overwritten by package updates. (The file with the same name under `/etc` takes precedence.)

It comments out configuration to the environment variable `CUDA_ENABLE_COREDUMP_ON_EXCEPTION`. This is a developer option that enables to generate GPU's core dump on any CUDA/GPU level errors, if enabled. See [CUDA-GDB:GPU core dump support](https://docs.nvidia.com/cuda/cuda-gdb/index.html#gpu-coredump) for more details.
}
```
[Service]
LimitNOFILE=65536
LimitCORE=infinity
#Environment=CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1
```

@ja:### PostgreSQLの起動
@en:### Start PostgreSQL

@ja{
PostgreSQLを起動します。

正常にセットアップが完了していれば、ログにPG-StromがGPUを認識した事を示すメッセージが記録されているはずです。
以下の例では、NVIDIA H100 (PCIE版; 80GB) を認識しており、また、NVME-SSDやネットワークカードごとに近傍のGPUがどれであるのか出力されています。
}
@en{
Start PostgreSQL service.

If PG-Strom is set up appropriately, it writes out log message which shows PG-Strom recognized GPU devices.
The example below recognized an NVIDIA H100 (PCIE; 80GB), and displays the closest GPU identifier for each NVME-SSD drive and network card.
}

```
# systemctl start postgresql-18
# journalctl -u postgresql-18
Dec 07 05:24:17 saba.heterodb.in systemd[1]: Starting postgresql-18.service - PostgreSQL 18 database server...
Dec 07 05:24:22 saba.heterodb.in postgres[151509]: 2026-12-07 05:24:22.009 JST [151509] LOG:  HeteroDB Extra module loaded [api_version=20250316,cufile=on,nvme_strom=off,nvidia-fs=on,githash=9ab855a77575cfc2ee5627a42577a51e7bb6b7d6]
Dec 07 05:24:22 saba.heterodb.in postgres[151509]: 2026-12-07 05:24:22.009 JST [151509] LOG:  HeteroDB License: { "version" : 2, "serial_nr" : "HDB-TRIAL", "issued_at" : "2026-12-06", "expired_at" : "2039-12-31", "nr_gpus" : 1, "gpus" : [ { "uuid" : "GPU-156b86ad-864c-d97d-4729-5c3405d88e76" } ]}
Dec 07 05:24:22 saba.heterodb.in postgres[151509]: 2026-12-07 05:24:22.009 JST [151509] LOG:  PG-Strom version 6.2.0 built for PostgreSQL 18 (githash: 0ce4797e3f8702c87ce813282562990da8b9ad39::local_changes)
Dec 07 05:24:22 saba.heterodb.in postgres[151509]: 2026-12-07 05:24:22.303 JST [151509] LOG:  PG-Strom binary built for CUDA 13.5 (CUDA runtime 13.5)
Dec 07 05:24:22 saba.heterodb.in postgres[151509]: 2026-12-07 05:24:22.303 JST [151509] LOG:  PG-Strom: GPU0 NVIDIA H100 PCIe (114 SMs; 1755MHz, L2 51200kB), RAM 79.19GB (5120bits, 1.52GHz), CC 9.0
Dec 07 05:24:22 saba.heterodb.in postgres[151509]: 2026-12-07 05:24:22.304 JST [151509] LOG:  [0000:42:00:0] GPU0 (NVIDIA H100 PCIe; GPU-156b86ad-864c-d97d-4729-5c3405d88e76)
Dec 07 05:24:22 saba.heterodb.in postgres[151509]: 2026-12-07 05:24:22.304 JST [151509] LOG:  [0000:09:00:0] nvme4 (SAMSUNG MZ1LB960HAJQ-00007) --> GPU0 [dist=130]
Dec 07 05:24:22 saba.heterodb.in postgres[151509]: 2026-12-07 05:24:22.304 JST [151509] LOG:  [0000:c3:00:0] nvme2 (KIOXIA KCD8XPUG1T92) --> GPU0 [dist=130]
Dec 07 05:24:22 saba.heterodb.in postgres[151509]: 2026-12-07 05:24:22.304 JST [151509] LOG:  [0000:c7:00:0] nvme3 (KIOXIA KCD8XPUG1T92) --> GPU0 [dist=130]
Dec 07 05:24:22 saba.heterodb.in postgres[151509]: 2026-12-07 05:24:22.304 JST [151509] LOG:  [0000:c5:00:0] nvme1 (KIOXIA KCD8XPUG1T92) --> GPU0 [dist=130]
Dec 07 05:24:22 saba.heterodb.in postgres[151509]: 2026-12-07 05:24:22.304 JST [151509] LOG:  [0000:41:00:0] mlx5_0 (MT4125) --> GPU0 [dist=130]
Dec 07 05:24:22 saba.heterodb.in postgres[151509]: 2026-12-07 05:24:22.304 JST [151509] LOG:  [0000:c1:00:0] nvme0 (KIOXIA KCD8XPUG1T92) --> GPU0 [dist=130]
Dec 07 05:24:22 saba.heterodb.in postgres[151509]: 2026-12-07 05:24:22.304 JST [151509] LOG:  [0000:41:00:1] mlx5_1 (MT4125) --> GPU0 [dist=130]
Dec 07 05:24:22 saba.heterodb.in postgres[151509]: 2026-12-07 05:24:22.428 JST [151509] LOG:  redirecting log output to logging collector process
Dec 07 05:24:22 saba.heterodb.in postgres[151509]: 2026-12-07 05:24:22.428 JST [151509] HINT:  Future log output will appear in directory "log".
Dec 07 05:24:22 saba.heterodb.in systemd[1]: Started postgresql-18.service - PostgreSQL 18 database server.
```

@ja:### PG-Stromエクステンションの作成
@en:### Creation of PG-Strom Extension

@ja{
最後に、PG-Stromに関連するSQL関数などのDBオブジェクトを作成します。
この手順はPostgreSQLのEXTENSION機能を用いてパッケージ化されており、SQLコマンドラインで`CREATE EXTENSION`コマンドを実行するだけです。
}
@en{
At the last, create database objects related to PG-Strom, like SQL functions.
This steps are packaged using EXTENSION feature of PostgreSQL. So, all you needs to run is `CREATE EXTENSION` on the SQL command line.
}
@ja{
なお、この手順は新しいデータベースを作成するたびに必要になる事に注意してください。
新しいデータベースを作成した時点で既にPG-Strom関連オブジェクトが作成されていてほしい場合は、予め`template1`データベースでPG-Stromエクステンションを作成しておけば、`CREATE DATABASE`コマンドの実行時に新しいデータベースへ設定がコピーされます。
}
@en{
Please note that this step is needed for each new database.
If you want PG-Strom is pre-configured on new database creation, you can create PG-Strom extension on the `template1` database, its configuration will be copied to the new database on `CREATE DATABASE` command.
}

```
$ psql -U postgres
psql (18.7)
Type "help" for help.

postgres=# CREATE EXTENSION pg_strom ;
CREATE EXTENSION
```

@ja{
以上でインストール作業は完了です。
}
@en{
That's all for the installation.
}

@ja:##PostGISのインストール
@en:##PostGIS Installation

@ja{
PG-Stromは一部のPostGIS関数のGPU処理をサポートしています。
本節ではPostGISのインストール手順について説明を行いますが、必要に応じて読み飛ばしてください。
}
@en{
PG-Strom supports execution of a part of PostGIS functions on GPU devices.
This section introduces the steps to install PostGIS module. Skip it on your demand.
}

@ja{
PostgreSQLと同様に、PostgreSQL Global Development GroupのyumリポジトリからPostGISモジュールをインストールする事ができます。
以下の例は、PostgreSQL v18向けにビルドされたPostGIS v3.6をインストールするものです。
}
@en{
PostGIS module can be installed from the yum repository by PostgreSQL Global Development Group, like PostgreSQL itself.
The example below shows the command to install PostGIS v3.6 built for PostgreSQL v18.
}

```
# dnf install postgis36_18
```

@ja{
データベースクラスタを作成してPostgreSQLサーバを起動し、SQLクライアントから`CREATE EXTENSION`コマンドを実行してGeometryデータ型や地理情報分析のためのSQL関数を作成します。
これでPostGISのインストールは完了です。
}
@en{
Start PostgreSQL server after the initial setup of database cluster, then run `CREATE EXTENSION` command from SQL client to define geometry data type and SQL functions for geoanalytics.
}

```
postgres=# CREATE EXTENSION postgis;
CREATE EXTENSION
```

@ja:##Ubuntu Linuxへのインストール
@en:##Installation on Ubuntu Linux

@ja{
現在のところ、Ubuntu Linux向けのパッケージは提供されていませんが、ソースコードからPG-Stromをビルドして動作させることができます。

OSのインストール後、それぞれUbuntu Linux向けのMOFEDドライバ、CUDA Toolkit、およびPostgreSQLをインストールしてください。

続いて、`heterodb-extra`パッケージをインストールします。
Ubuntu Linux 用の `.deb` パッケージが提供されていますので、その時点の最新版を[SWDC](https://heterodb.github.io/swdc/)より入手してください。
}
@en{
Although PG-Strom packages are not available for Ubuntu Linux right now, you can build and run PG-Strom from the source code.

After the installation of Ubuntu Linux, install the MOFED driver, CUDA Toolkit, and PostgreSQL for Ubuntu Linux, respectively.

Next, install the `heterodb-extra` package.
A `.deb` package for Ubuntu Linux is provided, so please obtain the latest version from the [SWDC](https://heterodb.github.io/swdc/).
}
```
$ wget https://heterodb.github.io/swdc/deb/heterodb-extra_6.7-1_amd64.deb
$ sudo dpkg -i heterodb-extra_6.7-1_amd64.deb
```

@ja{
PG-Stromはソースコードをチェックアウトしてインストールします。
この時、ターゲットとするPostgreSQLの`pg_config`を指定するのを忘れないようにしてください。

インストール後の設定は Red Hat Enterprise Linux や Rocky Linux の場合とほぼ同じです。
}
@en{
Checkout the source code of PG-Strom, build and install as follows.
At this time, do not forget to specify the target PostgreSQL by `pg_config`.

Post-installation configuration is almost same as for Red Hat Enterprise Linux or Rocky Linux.
}
```
$ git clone https://github.com/heterodb/pg-strom.git
$ cd pg-strom/src
$ make PG_CONFIG=/path/to/pgsql/bin/pg_config -j 8
$ sudo make PG_CONFIG=/path/to/pgsql/bin/pg_config install
```
@ja{
ただし、パッケージインストールしたPostgreSQLを使用してsystemctl経由でこれを起動する場合、PATH環境変数がクリアされてしまいます。（これはおそらくセキュリティ面での理由でしょう）
そのため、初回起動時にGPUバイナリをビルドするために起動したスクリプトが正しく動作しません。
これを避けるため、Ubuntu Linuxを利用する場合は`/etc/postgresql/PGVERSION/main/environment`に以下の内容を追記してください。
}
@en{
However, if you use a packaged PostgreSQL and start it by systemctl command, the PATH environment variable will be cleared (probably for security reasons).
As a result, the script launched to build the GPU binary on the first startup will not work properly.
To avoid this, if you are using Ubuntu Linux, add the following line to `/etc/postgresql/main/PGVERSION/environment`.
}
```
/etc/postgresql/PGVERSION/main/environment:


PATH='/usr/local/cuda/bin:/usr/bin:/bin'
```
