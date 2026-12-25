targetScope = 'resourceGroup'

@description('The disposable Azure ML workspace name. Records dependency ownership.')
param workspaceName string

@description('A globally unique, lowercase alphanumeric suffix for storage, ACR and Key Vault.')
@minLength(6)
@maxLength(16)
param suffix string

param location string = resourceGroup().location

var projectTags = {
  'denialguard-project': 'milestone-6a'
  'denialguard-workspace': workspaceName
}

resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: 'dg${suffix}store'
  location: location
  tags: projectTags
  kind: 'StorageV2'
  sku: { name: 'Standard_LRS' }
  properties: {
    accessTier: 'Hot'
    allowBlobPublicAccess: false
    minimumTlsVersion: 'TLS1_2'
    supportsHttpsTrafficOnly: true
  }
}

resource registry 'Microsoft.ContainerRegistry/registries@2023-07-01' = {
  name: 'dg${suffix}acr'
  location: location
  tags: projectTags
  sku: { name: 'Basic' }
  properties: {
    adminUserEnabled: false
  }
}

resource vault 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: 'dg-${suffix}-kv'
  location: location
  tags: projectTags
  properties: {
    tenantId: subscription().tenantId
    enableRbacAuthorization: true
    enableSoftDelete: true
    enablePurgeProtection: false
    softDeleteRetentionInDays: 7
    sku: { family: 'A', name: 'standard' }
  }
}

resource logs 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: 'dg-${suffix}-logs'
  location: location
  tags: projectTags
  properties: {
    sku: { name: 'PerGB2018' }
    retentionInDays: 30
    workspaceCapping: { dailyQuotaGb: json('0.1') }
  }
}

resource insights 'Microsoft.Insights/components@2020-02-02' = {
  name: 'dg-${suffix}-insights'
  location: location
  tags: projectTags
  kind: 'web'
  properties: {
    Application_Type: 'web'
    WorkspaceResourceId: logs.id
  }
}

resource endpointIdentity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: 'dg-${suffix}-endpoint'
  location: location
  tags: projectTags
}

output storageId string = storage.id
output containerRegistryId string = registry.id
output keyVaultId string = vault.id
output applicationInsightsId string = insights.id
output logAnalyticsId string = logs.id
output endpointIdentityId string = endpointIdentity.id
output endpointIdentityPrincipalId string = endpointIdentity.properties.principalId
