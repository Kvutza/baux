//! Translation from public `RegionalSearchSpec` to runtime
//! `MultiTrustRegionConfig`.

use crate::config::{
    AcquisitionConfig, ObservationSharing, RegionAllocation, RegionController as SpecController,
    RegionMemory, RegionalSearchSpec, RestartCenter, TrustRegionBounds,
};
use crate::trust_region::TRLengthConfig;

use super::{
    AllocationPolicy, MultiTrustRegionConfig, RegionController, RestartCenterPolicy,
    RestartCenterSelection, RestartMemoryPolicy, SharingPolicy,
};

pub(crate) fn map_sharing(sharing: ObservationSharing) -> SharingPolicy {
    match sharing {
        ObservationSharing::BoxContain => SharingPolicy::BoxContain,
        ObservationSharing::EllipsoidBall => SharingPolicy::EllipsoidBall,
        ObservationSharing::NearestCenter => SharingPolicy::NearestCenter,
        ObservationSharing::OriginOnly => SharingPolicy::OriginOnly,
    }
}

fn map_allocation(allocation: RegionAllocation) -> AllocationPolicy {
    match allocation {
        RegionAllocation::IncumbentUcb1 => AllocationPolicy::IncumbentUcb1,
        RegionAllocation::LeastTrials => AllocationPolicy::LeastTrials,
        RegionAllocation::JointAcquisition => AllocationPolicy::JointAcquisition,
    }
}

fn map_controller(controller: SpecController) -> RegionController {
    match controller {
        SpecController::Turbo => RegionController::Turbo,
        SpecController::FixedRadius => RegionController::FixedRadius,
    }
}

fn map_memory(memory: RegionMemory) -> RestartMemoryPolicy {
    match memory {
        RegionMemory::Fresh => RestartMemoryPolicy::Fresh,
        RegionMemory::RetainRelevant => RestartMemoryPolicy::RetainRelevant,
    }
}

fn map_center(center: RestartCenter) -> RestartCenterSelection {
    match center {
        RestartCenter::First => RestartCenterSelection::First,
        RestartCenter::Maximin => RestartCenterSelection::Maximin,
    }
}

impl RegionalSearchSpec {
    pub(crate) fn runtime(
        &self,
        bounds: &TrustRegionBounds,
    ) -> Result<MultiTrustRegionConfig, String> {
        self.validate()?;
        bounds.validate()?;
        let mut config = MultiTrustRegionConfig::new(
            self.count,
            TRLengthConfig::new(bounds.initial, bounds.min, bounds.max),
        );
        config.sharing_policy = map_sharing(self.sharing);
        config.allocation_policy = map_allocation(self.allocation);
        config.controller = map_controller(self.controller);
        config.succ_tolerance = self.success_tolerance;
        config.fail_tolerance = self.failure_tolerance;
        config.restart_memory_policy = map_memory(self.restart_memory);
        config.restart_center_policy = RestartCenterPolicy {
            candidates: self.restart_candidates,
            selection: map_center(self.restart_center),
        };
        config.region_acquisitions = if self.acquisitions.is_empty() {
            vec![None; self.count]
        } else {
            self.acquisitions
                .iter()
                .map(|item| item.as_ref().map(AcquisitionConfig::from_spec))
                .collect()
        };
        Ok(config)
    }
}
