<#
.SYNOPSIS
RAM-safe single-site WebArena Docker controller (start / stop / reset / status).
Runs ONLY one WebArena container at a time to avoid 16-32 GB RAM exhaustion.

.EXAMPLE
.\scripts\reset_webarena.ps1 -Site shopping -Action start
.\scripts\reset_webarena.ps1 -Site shopping -Action reset
.\scripts\reset_webarena.ps1 -Site reddit -Action start
#>

param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("shopping", "reddit", "gitlab", "cms")]
    [string]$Site,

    [Parameter(Mandatory = $true)]
    [ValidateSet("start", "stop", "reset", "status")]
    [string]$Action
)

$ErrorActionPreference = "Stop"

# Preflight: ensure Docker Desktop daemon is running before touching containers
docker info 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Error "Docker daemon is not running. Open Docker Desktop, wait for 'Engine running', and retry."
    exit 1
}

$SiteMap = @{
    shopping = @{ Container = "shopping"; Image = "shopping_final_0712"; Port = "7770:80"; EnvVar = "WA_SHOPPING"; Url = "http://localhost:7770" }
    reddit   = @{ Container = "forum";    Image = "postmill-populated-exposed-withimg"; Port = "9999:80"; EnvVar = "WA_REDDIT"; Url = "http://localhost:9999" }
    gitlab   = @{ Container = "gitlab";   Image = "gitlab-populated-final-port8023"; Port = "8023:8023"; EnvVar = "WA_GITLAB"; Url = "http://localhost:8023" }
    cms      = @{ Container = "shopping_admin"; Image = "shopping_admin_final_0719"; Port = "7780:80"; EnvVar = "WA_CMS"; Url = "http://localhost:7780" }
}

$cfg = $SiteMap[$Site]
$container = $cfg.Container

function Remove-ContainerIfExists {
    param([string]$Name)
    $id = docker ps -aq --filter "name=^/$Name$"
    if ($id) {
        docker rm -f $Name | Out-Null
    }
}

function Assert-ImageExists {
    param([string]$ImageName)
    $img = docker images -q $ImageName
    if (-not $img) {
        Write-Error (
            "Docker image '$ImageName' is not present locally. " +
            "Download/load the WebArena Docker archive (e.g. `docker load -i <image>.tar` from the official WebArena environment setup) and retry."
        )
        exit 1
    }
}

function Stop-OtherSites {
    param([string]$KeepContainer)
    foreach ($k in $SiteMap.Keys) {
        $c = $SiteMap[$k].Container
        if ($c -ne $KeepContainer) {
            Remove-ContainerIfExists -Name $c
        }
    }
}

switch ($Action) {
    "status" {
        docker ps -a --filter "name=$container" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
    }
    "stop" {
        Write-Host "Stopping and removing WebArena container '$container'..."
        Remove-ContainerIfExists -Name $container
    }
    "start" {
        Stop-OtherSites -KeepContainer $container
        $existing = docker ps -aq --filter "name=^/$container$"
        if ($existing) {
            Write-Host "Starting existing container '$container'..."
            docker start $container | Out-Null
        } else {
            Assert-ImageExists -ImageName $cfg.Image
            Write-Host "Creating fresh container '$container' from image '$($cfg.Image)' on $($cfg.Port)..."
            docker run --name $container -p $($cfg.Port) -d $($cfg.Image) | Out-Null
            if ($Site -eq "shopping") {
                Write-Host "Waiting 45s for Magento/MySQL to boot, then setting base-url to $($cfg.Url)..."
                Start-Sleep -Seconds 45
                docker exec $container /var/www/magento2/bin/magento setup:store-config:set --base-url="$($cfg.Url)" | Out-Null
                docker exec $container mysql -u magentouser -pMyPassword magentodb -e "UPDATE core_config_data SET value='$($cfg.Url)/' WHERE path = 'web/secure/base_url';" | Out-Null
                docker exec $container /var/www/magento2/bin/magento cache:flush | Out-Null
            }
        }
        Write-Host "Set $($cfg.EnvVar)=$($cfg.Url)"
    }
    "reset" {
        Stop-OtherSites -KeepContainer $container
        Assert-ImageExists -ImageName $cfg.Image
        Write-Host "Resetting '$container' to clean image state..."
        Remove-ContainerIfExists -Name $container
        docker run --name $container -p $($cfg.Port) -d $($cfg.Image) | Out-Null
        if ($Site -eq "shopping") {
            Write-Host "Waiting 45s for Magento/MySQL to boot, then setting base-url to $($cfg.Url)..."
            Start-Sleep -Seconds 45
            docker exec $container /var/www/magento2/bin/magento setup:store-config:set --base-url="$($cfg.Url)" | Out-Null
            docker exec $container mysql -u magentouser -pMyPassword magentodb -e "UPDATE core_config_data SET value='$($cfg.Url)/' WHERE path = 'web/secure/base_url';" | Out-Null
            docker exec $container /var/www/magento2/bin/magento cache:flush | Out-Null
        }
        Write-Host "Reset complete. $($cfg.EnvVar)=$($cfg.Url)"
    }
}
